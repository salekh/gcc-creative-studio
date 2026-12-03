# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Service for workbench project and timeline management."""

import asyncio
import datetime
import gc
import ipaddress
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from google.cloud.logging.handlers import CloudLoggingHandler
from google.cloud.logging import Client as LoggerClient
from urllib.parse import urlparse

import httpx
from fastapi import Depends, HTTPException, status
from google.cloud import storage

from src.auth.iam_signer_credentials_service import IamSignerCredentials
from src.common.base_dto import (
    GenerationModelEnum,
    MimeTypeEnum,
    AspectRatioEnum,
)
from src.common.media_utils import generate_thumbnail
from src.common.schema.media_item_model import (
    AssetRoleEnum,
    JobStatusEnum,
    MediaItemModel,
    SourceAssetLink,
    SourceMediaItemLink,
)
from src.common.storage_service import GcsService
from src.folders.agent_output_folder import resolve_agent_output_folder_id
from src.galleries.dto.gallery_response_dto import MediaItemResponse
from src.images.repository.media_item_repository import MediaRepository
from src.source_assets.repository.source_asset_repository import (
    SourceAssetRepository,
)
from src.users.user_model import UserModel
from src.workbench.dto.workbench_dto import (
    AudioClip,
    RenderTimelineResponse,
    TimelineCreate,
    TimelineRequest,
    TimelineResponse,
    TimelineUpdate,
    VideoClip,
    VideoTimeline,
)
from src.workbench.ffmpeg_service import FFmpegService
from src.workbench.repository.timeline_repository import TimelineRepository

logger = logging.getLogger(__name__)


def _process_timeline_in_background(
    media_item_id: int,
    timeline_id: int,
):
    from src.database import WorkerDatabase

    worker_logger = logging.getLogger(f"timeline_worker.{media_item_id}")
    worker_logger.setLevel(logging.INFO)

    try:
        if worker_logger.hasHandlers():
            worker_logger.handlers.clear()

        if os.getenv("ENVIRONMENT") == "production":
            log_client = LoggerClient()
            handler = CloudLoggingHandler(
                log_client,
                name=f"timeline_worker.{media_item_id}",
            )
            worker_logger.addHandler(handler)
        else:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                "%(asctime)s - [TIMELINE_WORKER] - %(levelname)s - %(message)s",
            )
            handler.setFormatter(formatter)
            worker_logger.addHandler(handler)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _async_worker():
            async with WorkerDatabase() as db_factory:
                async with db_factory() as db:
                    from src.workbench.repository.timeline_repository import (
                        TimelineRepository,
                    )
                    from src.workbench.workbench_service import WorkbenchService
                    from src.source_assets.repository.source_asset_repository import (
                        SourceAssetRepository,
                    )
                    from src.auth.iam_signer_credentials_service import (
                        IamSignerCredentials,
                    )
                    from types import SimpleNamespace

                    timeline_repo = TimelineRepository(db)
                    media_repo = MediaRepository(db)
                    source_asset_repo = SourceAssetRepository(db)
                    gcs_service = GcsService()
                    ffmpeg_service = FFmpegService()

                    service = WorkbenchService(
                        gcs_service=gcs_service,
                        timeline_repo=timeline_repo,
                        media_repo=media_repo,
                        source_asset_repo=source_asset_repo,
                        iam_signer_credentials=IamSignerCredentials(),
                        ffmpeg_service=ffmpeg_service,
                    )

                    try:
                        timeline = await timeline_repo.get_by_id_with_details(
                            timeline_id
                        )
                        if not timeline:
                            worker_logger.error("Timeline not found")
                            await media_repo.update(
                                media_item_id,
                                {
                                    "status": JobStatusEnum.FAILED,
                                    "error_message": "Timeline not found",
                                },
                            )
                            return

                        # Enrich timeline to get presigned URLs scoped to its workspace
                        tl_workspace_id = (
                            await service._resolve_timeline_workspace_id(
                                timeline
                            )
                        )
                        await service._enrich_timeline(
                            timeline, workspace_id=tl_workspace_id
                        )

                        output_path, temp_dir = await service._stitch_timeline(
                            timeline
                        )

                        try:
                            final_gcs_uri = await asyncio.to_thread(
                                gcs_service.upload_file_to_gcs,
                                local_path=output_path,
                                destination_blob_name=f"videos/{media_item_id}.mp4",
                                mime_type="video/mp4",
                            )

                            thumbnail_path = await asyncio.to_thread(
                                generate_thumbnail, output_path
                            )
                            thumbnail_gcs_uri = None
                            if thumbnail_path:
                                thumbnail_gcs_uri = await asyncio.to_thread(
                                    gcs_service.upload_file_to_gcs,
                                    local_path=thumbnail_path,
                                    destination_blob_name=f"thumbnails/{media_item_id}.png",
                                    mime_type="image/png",
                                )

                            update_data = {
                                "gcs_uris": (
                                    [final_gcs_uri] if final_gcs_uri else []
                                ),
                                "status": JobStatusEnum.COMPLETED,
                            }
                            if thumbnail_gcs_uri:
                                update_data["thumbnail_uris"] = [
                                    thumbnail_gcs_uri
                                ]
                            await media_repo.update(media_item_id, update_data)
                        finally:
                            if os.path.exists(temp_dir):
                                shutil.rmtree(temp_dir)
                            if thumbnail_path and os.path.exists(thumbnail_path):  # type: ignore
                                os.remove(thumbnail_path)
                    except Exception as e:
                        worker_logger.error(
                            f"Error rendering timeline: {e}", exc_info=True
                        )
                        await media_repo.update(
                            media_item_id,
                            {
                                "status": JobStatusEnum.FAILED,
                                "error_message": f"Render failed: {str(e)}",
                            },
                        )

        loop.run_until_complete(_async_worker())
        loop.close()

    except Exception as e:
        worker_logger.error(
            "Timeline generation task failed.",
            extra={"json_fields": {"media_id": media_item_id, "error": str(e)}},
            exc_info=True,
        )


class WorkbenchService:
    def __init__(
        self,
        gcs_service: GcsService = Depends(),
        timeline_repo: TimelineRepository = Depends(),
        media_repo: MediaRepository = Depends(),
        source_asset_repo: SourceAssetRepository = Depends(),
        iam_signer_credentials: IamSignerCredentials = Depends(),
        ffmpeg_service: FFmpegService = Depends(),
    ):
        self.gcs_service = gcs_service
        self.timeline_repo = timeline_repo
        self.media_repo = media_repo
        self.source_asset_repo = source_asset_repo
        self.iam_signer_credentials = iam_signer_credentials
        self.ffmpeg_service = ffmpeg_service
        self.storage_client = storage.Client()

    async def _resolve_timeline_workspace_id(
        self, timeline: TimelineResponse, storyboard_id: int | None = None
    ) -> int | None:
        """Resolves workspace_id for a timeline from its storyboard or attribute.

        Prefers the authoritative scalar ``storyboards.workspace_id`` lookup
        whenever ``storyboard_id`` is present and an ``AsyncSession`` is
        available (avoiding ``_model_to_dto``'s fallback string
        ``str(storyboard_id or 1)`` when ``timelines.workspace_id`` is NULL).
        Standalone timelines with neither storyboard_id nor numeric workspace_id
        return None (soft-delete filtering still applies in _enrich_timeline).
        """
        sb_id = storyboard_id
        if sb_id is None:
            sb_id = getattr(timeline, "storyboard_id", None)

        db = getattr(self.timeline_repo, "db", None)
        if sb_id is not None and db is not None:
            try:
                from sqlalchemy.ext.asyncio import AsyncSession
                from src.projects.project_repository import StoryboardRepository

                if isinstance(db, AsyncSession):
                    ownership = await StoryboardRepository(
                        db
                    ).get_ownership_info(int(sb_id))
                    if (
                        ownership is not None
                        and isinstance(ownership[1], int)
                        and not isinstance(ownership[1], bool)
                    ):
                        return ownership[1]
            except Exception as e:
                logger.warning(
                    "Failed to resolve workspace_id for storyboard %s: %s",
                    sb_id,
                    e,
                )

        direct_ws = getattr(timeline, "workspace_id", None)
        if isinstance(direct_ws, int) and not isinstance(direct_ws, bool):
            return direct_ws
        if isinstance(direct_ws, str) and direct_ws.isdigit():
            return int(direct_ws)
        return None

    async def _enrich_timeline(
        self, timeline: TimelineResponse, workspace_id: int | None = None
    ):
        """Enriches a timeline with presigned URLs for video and audio clips."""

        def _item_allowed(item: object, *, allow_system: bool = False) -> bool:
            if isinstance(getattr(item, "deleted_at", None), datetime.datetime):
                return False
            if allow_system and str(
                getattr(item, "scope", "")
            ).lower().endswith("system"):
                return True
            if workspace_id is None:
                return False
            item_ws = getattr(item, "workspace_id", None)
            return isinstance(item_ws, int) and item_ws == workspace_id

        for clip in timeline.video_clips:
            if clip.asset_ref:
                gcs_uri = None
                thumb_gcs_uri = None
                if clip.asset_ref.type == "media_item":
                    media_item_id = (
                        int(clip.asset_ref.id)
                        if str(clip.asset_ref.id).isdigit()
                        else None
                    )
                    if media_item_id:
                        media_item = await self.media_repo.get_by_id(
                            media_item_id
                        )
                        if (
                            media_item
                            and _item_allowed(media_item)
                            and media_item.gcs_uris
                        ):
                            gcs_uri = media_item.gcs_uris[0]
                            if media_item.thumbnail_uris:
                                thumb_gcs_uri = media_item.thumbnail_uris[0]
                elif clip.asset_ref.type == "source_asset":
                    source_asset_id = (
                        int(clip.asset_ref.id)
                        if str(clip.asset_ref.id).isdigit()
                        else None
                    )
                    if source_asset_id:
                        source_asset = await self.source_asset_repo.get_by_id(
                            source_asset_id
                        )
                        if (
                            source_asset
                            and _item_allowed(source_asset, allow_system=True)
                            and source_asset.gcs_uri
                        ):
                            gcs_uri = source_asset.gcs_uri
                            thumb_gcs_uri = source_asset.thumbnail_gcs_uri

                if gcs_uri:
                    presigned_url = await asyncio.to_thread(
                        self.iam_signer_credentials.generate_presigned_url,
                        gcs_uri,
                    )
                    clip.presigned_url = presigned_url
                if thumb_gcs_uri:
                    presigned_thumb_url = await asyncio.to_thread(
                        self.iam_signer_credentials.generate_presigned_url,
                        thumb_gcs_uri,
                    )
                    clip.presigned_thumbnail_url = presigned_thumb_url

        for clip in timeline.audio_clips:
            if clip.asset_ref:
                gcs_uri = None
                if clip.asset_ref.type == "media_item":
                    media_item_id = (
                        int(clip.asset_ref.id)
                        if str(clip.asset_ref.id).isdigit()
                        else None
                    )
                    if media_item_id:
                        media_item = await self.media_repo.get_by_id(
                            media_item_id
                        )
                        if (
                            media_item
                            and _item_allowed(media_item)
                            and media_item.gcs_uris
                        ):
                            gcs_uri = media_item.gcs_uris[0]
                elif clip.asset_ref.type == "source_asset":
                    source_asset_id = (
                        int(clip.asset_ref.id)
                        if str(clip.asset_ref.id).isdigit()
                        else None
                    )
                    if source_asset_id:
                        source_asset = await self.source_asset_repo.get_by_id(
                            source_asset_id
                        )
                        if (
                            source_asset
                            and _item_allowed(source_asset, allow_system=True)
                            and source_asset.gcs_uri
                        ):
                            gcs_uri = source_asset.gcs_uri

                if gcs_uri:
                    presigned_url = await asyncio.to_thread(
                        self.iam_signer_credentials.generate_presigned_url,
                        gcs_uri,
                    )
                    clip.presigned_url = presigned_url

    async def create_timeline(
        self,
        timeline_create: TimelineCreate,
        reuse_for_storyboard: bool = False,
    ) -> TimelineResponse:
        """Creates a timeline.

        With ``reuse_for_storyboard`` (the agent's path) a storyboard that
        already has a timeline gets that timeline replaced in place instead
        of a second record: Izumi re-creates the timeline on every stitch, and
        the Workbench follows ``storyboard.timeline_id``, which would otherwise
        keep pointing at the first, stale cut.
        """
        storyboard_id = getattr(timeline_create, "storyboard_id", None)
        if reuse_for_storyboard and storyboard_id is not None:
            try:
                existing = await self.timeline_repo.find_by_storyboard(
                    int(storyboard_id)
                )
            except (ValueError, TypeError):
                existing = []
            if existing:
                # The repo returns ``VideoTimeline`` DTOs: the id is
                # ``timeline_id`` (a str or int), not ``id``.
                def _tid(t: TimelineResponse) -> int:
                    try:
                        return int(t.timeline_id) if t.timeline_id else 0
                    except (ValueError, TypeError):
                        return 0

                target_id = max(_tid(t) for t in existing)
                updated = None
                if target_id:
                    updated = await self.timeline_repo.update_timeline(
                        target_id, timeline_create
                    )
                if updated:
                    logger.info(
                        "Timeline %s replaced in place for storyboard %s",
                        target_id,
                        storyboard_id,
                    )
                    await self._enrich_timeline(
                        updated,
                        workspace_id=await self._resolve_timeline_workspace_id(
                            updated, storyboard_id=int(storyboard_id)
                        ),
                    )
                    return updated
        timeline = await self.timeline_repo.create_timeline(timeline_create)
        sb_id_int = (
            int(storyboard_id)
            if storyboard_id is not None and str(storyboard_id).isdigit()
            else None
        )
        await self._enrich_timeline(
            timeline,
            workspace_id=await self._resolve_timeline_workspace_id(
                timeline, storyboard_id=sb_id_int
            ),
        )
        return timeline

    async def get_timeline(self, timeline_id: int) -> TimelineResponse | None:
        timeline = await self.timeline_repo.get_by_id_with_details(timeline_id)
        if timeline:
            await self._enrich_timeline(
                timeline,
                workspace_id=await self._resolve_timeline_workspace_id(
                    timeline
                ),
            )
        return timeline

    async def list_timelines(
        self, storyboard_id: int
    ) -> list[TimelineResponse]:
        timelines = await self.timeline_repo.find_by_storyboard(storyboard_id)
        for t in timelines:
            await self._enrich_timeline(
                t,
                workspace_id=await self._resolve_timeline_workspace_id(
                    t, storyboard_id=storyboard_id
                ),
            )
        return timelines

    async def update_timeline(
        self, timeline_id: int, timeline_update: TimelineUpdate
    ) -> TimelineResponse | None:
        timeline = await self.timeline_repo.update_timeline(
            timeline_id, timeline_update
        )
        if timeline:
            await self._enrich_timeline(
                timeline,
                workspace_id=await self._resolve_timeline_workspace_id(
                    timeline
                ),
            )
        return timeline

    async def delete_timeline(self, timeline_id: int) -> bool:
        return await self.timeline_repo.delete_timeline(timeline_id)

    async def render_timeline_by_id(
        self, timeline_id: int, user: UserModel, executor: ThreadPoolExecutor
    ) -> MediaItemResponse | None:
        timeline = await self.get_timeline(timeline_id)
        if not timeline:
            return None

        ws_id = await self._resolve_timeline_workspace_id(timeline)
        if ws_id is None:
            raise HTTPException(
                status_code=400,
                detail="Timeline has no valid numeric workspace_id.",
            )

        def _clip_item_allowed(
            item: object, *, allow_system: bool = False
        ) -> bool:
            if isinstance(getattr(item, "deleted_at", None), datetime.datetime):
                return False
            if allow_system and str(
                getattr(item, "scope", "")
            ).lower().endswith("system"):
                return True
            item_ws = getattr(item, "workspace_id", None)
            return isinstance(item_ws, int) and item_ws == ws_id

        source_assets = []
        source_media_items = []
        timeline_aspect_ratio = AspectRatioEnum.RATIO_16_9
        aspect_ratio_resolved = False

        for is_video, clips in (
            (True, timeline.video_clips),
            (False, timeline.audio_clips),
        ):
            for clip in clips:
                if not clip.asset_ref:
                    continue
                ref = clip.asset_ref
                item_id = int(ref.id) if str(ref.id).isdigit() else None
                if not item_id:
                    continue
                if ref.type == "source_asset":
                    asset = await self.source_asset_repo.get_by_id(item_id)
                    if not asset or not _clip_item_allowed(
                        asset, allow_system=True
                    ):
                        raise HTTPException(
                            status_code=403,
                            detail="Timeline references an unauthorized source asset.",
                        )
                    source_assets.append(
                        SourceAssetLink(
                            asset_id=item_id,
                            role=AssetRoleEnum.CONCATENATION_SOURCE,
                        )
                    )
                    if (
                        is_video
                        and not aspect_ratio_resolved
                        and getattr(asset, "aspect_ratio", None)
                    ):
                        timeline_aspect_ratio = asset.aspect_ratio
                        aspect_ratio_resolved = True
                elif ref.type == "media_item":
                    media_item = await self.media_repo.get_by_id(item_id)
                    if not media_item or not _clip_item_allowed(media_item):
                        raise HTTPException(
                            status_code=403,
                            detail="Timeline references an unauthorized media item.",
                        )
                    source_media_items.append(
                        SourceMediaItemLink(
                            media_item_id=item_id,
                            media_index=0,
                            role=AssetRoleEnum.CONCATENATION_SOURCE,
                        )
                    )
                    if (
                        is_video
                        and not aspect_ratio_resolved
                        and getattr(media_item, "aspect_ratio", None)
                    ):
                        timeline_aspect_ratio = media_item.aspect_ratio
                        aspect_ratio_resolved = True

        folder_id = await resolve_agent_output_folder_id(
            self.media_repo.db, ws_id, user
        )
        new_media_item = MediaItemModel(
            prompt=f"Render of timeline {timeline_id}",
            mime_type=MimeTypeEnum.VIDEO_MP4,
            status=JobStatusEnum.PROCESSING,
            user_id=user.id,
            user_email=user.email,
            workspace_id=ws_id,
            folder_id=folder_id,
            model=GenerationModelEnum.WORKBENCH_RENDER,
            aspect_ratio=timeline_aspect_ratio,
            gcs_uris=[],
            num_media=1,
            source_assets=source_assets,
            source_media_items=source_media_items,
        )
        db_item = await self.media_repo.create(new_media_item)

        executor.submit(
            _process_timeline_in_background,
            db_item.id,
            timeline_id,
        )

        return MediaItemResponse.model_validate(db_item)

    async def render_timeline(
        self, request: TimelineRequest
    ) -> tuple[str, str]:
        """Legacy render method for backwards compatibility."""
        if not request.clips:
            raise ValueError("No clips provided")

        temp_dir = tempfile.mkdtemp(prefix="workbench_render_")
        try:
            video_clips = sorted(
                [c for c in request.clips if c.type == "video"],
                key=lambda x: x.start_time,
            )
            audio_clips = sorted(
                [c for c in request.clips if c.type == "audio"],
                key=lambda x: x.start_time,
            )
            if not video_clips:
                raise ValueError("No video clips found in timeline.")

            url_to_local_path = {}
            all_unique_urls = set(c.url for c in request.clips)
            unique_urls_list = list(all_unique_urls)
            url_to_input_idx = {
                url: i for i, url in enumerate(unique_urls_list)
            }

            for i, url in enumerate(unique_urls_list):
                ext = ".mp4"
                filename = f"asset_{i}{ext}"
                local_path = os.path.join(temp_dir, filename)
                await self._download_asset(url, local_path)
                url_to_local_path[url] = local_path

            output_path = os.path.join(temp_dir, "output.mp4")
            asset_info = {}
            for url in unique_urls_list:
                info = await self.ffmpeg_service.get_media_info(
                    url_to_local_path[url]
                )
                asset_info[url] = {
                    "has_video": any(
                        s["codec_type"] == "video" for s in info["streams"]
                    ),
                    "has_audio": any(
                        s["codec_type"] == "audio" for s in info["streams"]
                    ),
                }

            input_args = []
            for url in unique_urls_list:
                input_args.extend(["-i", url_to_local_path[url]])

            filter_chains = []
            concat_v_in = []
            concat_a_in = []

            for i, clip in enumerate(video_clips):
                input_idx = url_to_input_idx[clip.url]
                info = asset_info[clip.url]
                v_label = f"[v{i}_trim]"
                if info["has_video"] and not request.hide_video:
                    filter_chains.append(
                        f"[{input_idx}:v]trim=start={clip.offset}:duration={clip.duration},setpts=PTS-STARTPTS{v_label}"
                    )
                else:
                    filter_chains.append(
                        f"color=s=1280x720:d={clip.duration}{v_label}"
                    )
                concat_v_in.append(v_label)

                a_label = f"[a{i}_trim]"
                filter_chains.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={clip.duration}{a_label}"
                )
                concat_a_in.append(a_label)

            v_main = "[v_main]"
            a_main_raw = "[a_main_raw]"
            concat_input_str = "".join(
                [f"{v}{a}" for v, a in zip(concat_v_in, concat_a_in)]
            )
            filter_chains.append(
                f"{concat_input_str}concat=n={len(video_clips)}:v=1:a=1{v_main}{a_main_raw}"
            )

            full_filter = ";".join(filter_chains)
            cmd = [
                "ffmpeg",
                "-y",
                *input_args,
                "-filter_complex",
                full_filter,
                "-map",
                v_main,
                "-map",
                a_main_raw,
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                output_path,
            ]
            process = await asyncio.to_thread(
                subprocess.run,
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if process.returncode != 0:
                raise RuntimeError(f"FFmpeg failed: {process.stderr.decode()}")

            return output_path, temp_dir
        except Exception as e:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            raise e

    async def _stitch_timeline(
        self, timeline: VideoTimeline
    ) -> tuple[str, str]:
        """Stitches a VideoTimeline object using FFmpeg and returns (output_path, temp_dir)."""
        return await self.ffmpeg_service.stitch_timeline(
            timeline, self._download_asset
        )

    async def _download_asset(self, url: str, dest: str):
        if not url:
            raise ValueError("Empty URL")
        if url.startswith("gs://"):
            await asyncio.to_thread(self._download_gcs_blob, url, dest)
        elif url.startswith("http://") or url.startswith("https://"):
            await asyncio.to_thread(self._download_safe_http_asset, url, dest)
        elif url.startswith("blob:"):
            raise ValueError("Cannot render local blob URLs.")
        else:
            raise ValueError(f"Unsupported URL scheme: {url}")

    def _download_safe_http_asset(self, url: str, dest: str):
        """Downloads an asset only from HTTPS Google Cloud Storage URLs for the configured bucket."""
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Only HTTPS asset URLs are permitted.")
        if parsed.username or parsed.password:
            raise ValueError("Credentials in asset URLs are not permitted.")

        hostname = parsed.hostname.lower().rstrip(".")
        allowed_bucket = getattr(self.gcs_service, "bucket_name", None) or ""
        if not allowed_bucket:
            raise ValueError("Configured GCS bucket is unavailable.")

        path_clean = parsed.path or ""
        if ".." in path_clean or "\\" in path_clean:
            raise ValueError("Invalid asset URL path.")

        is_allowed_gcs_host = False
        if hostname in ("storage.googleapis.com", "storage.cloud.google.com"):
            if path_clean.startswith(f"/{allowed_bucket}/"):
                is_allowed_gcs_host = True
        elif hostname == f"{allowed_bucket}.storage.googleapis.com":
            if len(path_clean) > 1:
                is_allowed_gcs_host = True

        if not is_allowed_gcs_host:
            raise ValueError(
                "Asset URL must reference the configured Google Cloud Storage bucket."
            )

        # Reject private, loopback, link-local (incl. metadata 169.254.169.254), or reserved IPs.
        addr_info = socket.getaddrinfo(
            hostname, parsed.port or 443, type=socket.SOCK_STREAM
        )
        if not addr_info:
            raise ValueError("Could not resolve asset URL host.")
        for _, _, _, _, sockaddr in addr_info:
            ip = ipaddress.ip_address(sockaddr[0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise ValueError(
                    "Asset URL resolves to a restricted IP address."
                )

        max_bytes = 500 * 1024 * 1024  # 500 MB safety cap
        written = 0
        with httpx.Client(follow_redirects=False, timeout=30.0) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    raise ValueError(
                        f"Failed to download asset (HTTP {resp.status_code})."
                    )
                with open(dest, "wb") as out_f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        written += len(chunk)
                        if written > max_bytes:
                            raise ValueError(
                                "Asset exceeds maximum allowed size."
                            )
                        out_f.write(chunk)

    def _download_gcs_blob(self, gcs_uri: str, dest: str):
        try:
            if ".." in gcs_uri or "\\" in gcs_uri:
                raise ValueError("Invalid GCS URI path.")
            bucket_name, blob_name = gcs_uri.replace("gs://", "", 1).split(
                "/", 1
            )
            allowed_bucket = getattr(self.gcs_service, "bucket_name", None)
            if allowed_bucket and bucket_name != allowed_bucket:
                raise ValueError(
                    "Access to external GCS buckets is not permitted."
                )
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.download_to_filename(dest)
        except Exception as e:
            logger.error(f"Failed to download GCS blob {gcs_uri}: {e}")
            raise e
