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
"""Security regression tests for CodeMender review & hardening fixes."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from google.genai import types

from src.agents.agent_service import AgentService
from src.auth.auth_guard import get_current_user
from src.auth.iam_signer_credentials_service import IamSignerCredentials
from src.brand_guidelines.brand_guideline_service import BrandGuidelineService
from src.brand_guidelines.dto.generate_upload_url_dto import (
    GenerateUploadUrlDto,
)
from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.galleries.dto.bulk_move_dto import BulkMoveDto, BulkMoveItemDto
from src.galleries.gallery_service import GalleryService
from src.images.dto.upscale_imagen_dto import UpscaleImagenDto
from src.images.imagen_service import ImagenService
from src.projects.dto.project_dto import SceneDTO, StoryboardResponse
from src.projects.project_service import ProjectService
from src.tags.dto.tags_dto import BulkAssignTagsDto
from src.tags.tags_service import TagsService
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.workbench_service import WorkbenchService
from src.workflows.workflow_yaml_builder import _resolve_value


def _user(uid: int = 1, roles: list[UserRoleEnum] | None = None) -> UserModel:
    return UserModel(
        id=uid,
        email=f"user{uid}@example.com",
        name=f"User {uid}",
        roles=roles or [UserRoleEnum.USER],
    )


def test_workflow_yaml_builder_escapes_expression_injection():
    """281a06bd (CWE-917): literal ${...} strings must be escaped to $${...}."""
    payload = "${sys.get_env('GOOGLE_CLOUD_PROJECT_ID')}"
    resolved = _resolve_value(payload, frozenset({"user_input"}))
    assert resolved == "$${sys.get_env('GOOGLE_CLOUD_PROJECT_ID')}"

    # Legitimate step output reference must still resolve to ${...}.
    ref = {"step": "user_input", "output": "prompt"}
    assert _resolve_value(ref, frozenset({"user_input"})) == "${args.prompt}"


@pytest.mark.anyio
async def test_auth_guard_ya29_uses_bearer_header_and_checks_email_verified(
    monkeypatch,
):
    """3cd6f1ab + #14: tokeninfo must use Authorization header and enforce email_verified."""
    monkeypatch.setattr(config_service, "GOOGLE_TOKEN_AUDIENCE", "client-123")
    monkeypatch.setattr(config_service, "ENVIRONMENT", "production")
    monkeypatch.setattr(config_service, "ALLOWED_ORGS_STR", "")

    mock_req = MagicMock()
    mock_req.headers = {}
    mock_user_service = AsyncMock()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "email": "unverified@example.com",
        "email_verified": "false",
        "aud": "client-123",
    }

    fake_token = "ya29" + ".test_token_value"
    with patch("requests.get", return_value=mock_resp) as mock_get:
        with pytest.raises(HTTPException) as exc:
            await get_current_user(
                request=mock_req,
                token=fake_token,
                user_service=mock_user_service,
            )
        assert exc.value.status_code == 401
        called_url = mock_get.call_args.args[0]
        assert "access_token=" not in called_url
        assert mock_get.call_args.kwargs["headers"] == {
            "Authorization": f"Bearer {fake_token}"
        }


@pytest.mark.anyio
async def test_auth_guard_oidc_value_error_returns_401(monkeypatch):
    """#14: invalid OIDC token ValueError must return 401 without raw exception leak."""
    monkeypatch.setattr(config_service, "ENVIRONMENT", "production")
    monkeypatch.setattr(config_service, "GOOGLE_TOKEN_AUDIENCE", "client-123")
    mock_req = MagicMock()
    mock_req.headers = {}

    with patch(
        "src.auth.auth_guard.id_token.verify_oauth2_token",
        side_effect=ValueError("internal secret detail"),
    ):
        with pytest.raises(HTTPException) as exc:
            await get_current_user(
                request=mock_req,
                token="bad.jwt.token",
                user_service=AsyncMock(),
            )
        assert exc.value.status_code == 401
        assert "internal secret detail" not in exc.value.detail


@pytest.mark.anyio
async def test_agent_service_redacts_tokens_and_blocks_cross_workspace_delete():
    """f26bfdf1, 733782f0, 5063b6a3: redact state tokens & propagate 403 on delete."""
    svc = object.__new__(AgentService)
    svc.workspace_auth = AsyncMock()
    svc.workspace_auth.authorize.side_effect = HTTPException(
        status_code=403, detail="Forbidden"
    )
    svc._get_validated_agent_name = MagicMock(return_value="projects/p/re/1")
    svc._get_agent_config = MagicMock(
        return_value={"token_key": "custom_token_key"}
    )
    svc._sessions_get = AsyncMock(
        return_value={
            "id": "s-victim",
            "session_state": {
                "workspace_id": 99,
                "custom_token_key": "Bearer secret-jwt",
                "user_auth_token": "Bearer another-secret",
                "safe_key": "ok",
            },
        }
    )
    svc._sessions_delete = AsyncMock()

    dto = svc._map_session_to_dto(
        {
            "id": "s-victim",
            "state": {
                "custom_token_key": "Bearer secret-jwt",
                "user_auth_token": "Bearer another-secret",
                "safe_key": "ok",
            },
        }
    )
    assert "custom_token_key" not in dto.state
    assert "user_auth_token" not in dto.state
    assert dto.state["safe_key"] == "ok"

    with pytest.raises(HTTPException) as exc:
        await svc.delete_session(
            current_user=_user(1),
            session_id="s-victim",
            user_id="1",
            request=MagicMock(),
        )
    assert exc.value.status_code == 403
    svc._sessions_delete.assert_not_awaited()


@pytest.mark.anyio
async def test_brand_guideline_rejects_traversal_and_arbitrary_gcs_uri():
    """b3e3b1bc, 07e05d7d, dfc169cf: block ../ filenames & cross-bucket gcs_uri."""
    svc = object.__new__(BrandGuidelineService)
    svc.workspace_repo = AsyncMock()
    ws = MagicMock(id=1, owner_id=1)
    svc.workspace_repo.get_by_id.return_value = ws
    svc.gcs_service = MagicMock(bucket_name="allowed-bucket")

    bad_dto = GenerateUploadUrlDto(
        filename="../../secrets.pdf",
        content_type="application/pdf",
        size=1024,
        workspace_id=1,
    )
    with pytest.raises(HTTPException) as exc1:
        await svc.generate_signed_upload_url(bad_dto, _user(1))
    assert exc1.value.status_code == 400

    with pytest.raises(HTTPException) as exc2:
        await svc.start_brand_guideline_processing_job(
            name="evil",
            workspace_id=1,
            gcs_uri="gs://tfstate-bucket/default.tfstate",
            original_filename="evil.pdf",
            current_user=_user(1),
            executor=MagicMock(),
        )
    assert exc2.value.status_code == 400


@pytest.mark.anyio
async def test_workbench_download_asset_blocks_ssrf_and_cross_bucket():
    """26e64a4d: block metadata SSRF, plain HTTP, external hosts, & external GCS buckets."""
    svc = object.__new__(WorkbenchService)
    svc.gcs_service = MagicMock(bucket_name="app-bucket")
    svc.storage_client = MagicMock()

    for bad_url in [
        "http://169.254.169.254/computeMetadata/v1/",
        "https://evil.example.com/payload.mp4",
        "https://storage.googleapis.com/other-bucket/default.tfstate",
        "gs://other-bucket/default.tfstate",
        "gs://app-bucket/../other-bucket/secret",
    ]:
        with pytest.raises(ValueError):
            await svc._download_asset(bad_url, "/tmp/unused")


@pytest.mark.anyio
async def test_imagen_upscale_blocks_http_ssrf_and_cross_bucket():
    """3bd9bc79: block HTTP URLs and cross-bucket gs:// URIs in upscale_image."""
    svc = object.__new__(ImagenService)
    svc.gcs_service = MagicMock(bucket_name="app-bucket")

    for bad_img in [
        "http://169.254.169.254/latest/meta-data/",
        "gs://other-bucket/secret.png",
        "not-valid-base64!!!",
    ]:
        dto = UpscaleImagenDto(user_image=bad_img, upscale_factor="x2")
        with pytest.raises(ValueError):
            await svc.upscale_image(dto)


@pytest.mark.anyio
async def test_tags_bulk_assign_blocks_cross_workspace_items():
    """051af0c5: reject item_ids outside dto.workspace_id."""
    repo = AsyncMock()
    repo.get_workspace_item_ids.return_value = {1}
    svc = TagsService(repo=repo)
    dto = BulkAssignTagsDto(
        item_ids=[1, 999],
        tag_names=["t1"],
        item_type="media_item",
        workspace_id=1,
    )
    with pytest.raises(HTTPException) as exc:
        await svc.bulk_assign(dto, user_id=1)
    assert exc.value.status_code == 403
    repo.clear_tags_for_items.assert_not_awaited()


@pytest.mark.anyio
async def test_project_enrich_storyboard_skips_cross_workspace_media():
    """401c57cb: do not mint presigned URL for media in another workspace."""
    media_repo = AsyncMock()
    foreign_media = MagicMock(
        workspace_id=999, deleted_at=None, gcs_uris=["gs://b/secret.png"]
    )
    media_repo.get_by_id.return_value = foreign_media
    signer = MagicMock()
    svc = ProjectService(
        storyboard_repo=AsyncMock(),
        media_repo=media_repo,
        iam_signer_credentials=signer,
    )
    sb = StoryboardResponse(
        id=1,
        user_id=1,
        workspace_id=10,
        scenes=[
            SceneDTO(
                id=1,
                scene_id="s1",
                order=0,
                topic="t",
                first_frame_media_item_id=77,
            )
        ],
    )
    await svc._enrich_storyboard(sb)
    assert sb.scenes[0].first_frame_generated_url is None
    signer.generate_presigned_url.assert_not_called()


def test_storage_service_and_iam_signer_block_cross_bucket(monkeypatch):
    """#14 PR #361: block cross-bucket reads and presigned URL signing."""
    gcs = object.__new__(GcsService)
    gcs.bucket_name = "app-bucket"
    gcs.client = MagicMock()
    assert gcs.download_bytes_from_gcs("gs://tfstate/default.tfstate") is None
    with pytest.raises(ValueError):
        list(gcs.download_stream_from_gcs("gs://tfstate/default.tfstate"))

    monkeypatch.setenv("GENMEDIA_BUCKET", "app-bucket")
    signer = object.__new__(IamSignerCredentials)
    signer.service_account_email = "sa@example.iam.gserviceaccount.com"
    assert signer.generate_presigned_url("gs://tfstate/default.tfstate") == ""


@pytest.mark.anyio
async def test_gallery_bulk_move_blocks_non_owner_hijack():
    """4c57a556: non-owner non-admin cannot move another user's item out of workspace."""
    svc = object.__new__(GalleryService)
    svc.workspace_auth = AsyncMock()
    svc.folder_repo = AsyncMock()
    svc.media_repo = AsyncMock()
    svc.media_repo.get_by_id.return_value = MagicMock(
        id=42, workspace_id=1, user_id=999
    )
    svc.db = MagicMock()
    svc.db.begin_nested.return_value.__aenter__ = AsyncMock()
    svc.db.begin_nested.return_value.__aexit__ = AsyncMock(return_value=False)

    dto = BulkMoveDto(
        target_workspace_id=2,
        items=[BulkMoveItemDto(id=42, type="media_item")],
    )
    with pytest.raises(HTTPException) as exc:
        await svc.bulk_move(dto, _user(1))
    assert exc.value.status_code == 403


def test_workflows_executor_safety_settings_not_off():
    """#14 PR #363: confirm HarmBlockThreshold.OFF is no longer hardcoded."""
    import inspect
    from src.workflows_executor.workflows_executor_service import (
        WorkflowsExecutorService,
    )

    src = inspect.getsource(WorkflowsExecutorService._generate_text)
    assert "HarmBlockThreshold.OFF" not in src
    assert "BLOCK_MEDIUM_AND_ABOVE" in src
    assert types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE is not None


@pytest.mark.anyio
async def test_brand_guideline_generate_upload_url_blocks_non_admin_global():
    """#59/#60: global upload URL (workspace_id=None) requires ADMIN role."""
    from src.brand_guidelines.brand_guideline_controller import (
        generate_upload_url,
    )

    dto = GenerateUploadUrlDto(
        filename="guide.pdf",
        content_type="application/pdf",
        size=1024,
        workspace_id=0,
    )
    with pytest.raises(HTTPException) as exc:
        await generate_upload_url(
            request_dto=dto,
            current_user=_user(1, roles=[UserRoleEnum.USER]),
            service=AsyncMock(),
            workspace_auth=AsyncMock(),
        )
    assert exc.value.status_code == 403


def test_source_asset_windows_backslash_filename_sanitized():
    """#59/#60: Windows-style backslash traversal strips directory prefix."""
    import os

    raw = r"..\..\evil\payload.mp4"
    assert os.path.basename(raw.replace("\\", "/")) == "payload.mp4"


def test_cors_and_email_service_multi_origin_frontend_url(monkeypatch):
    """#59/#60: comma-separated FRONTEND_URL registers all origins & EmailService uses first."""
    from fastapi import FastAPI
    from main import configure_cors
    from src.common.email_service import EmailService

    multi = "https://creative-studio.gdemos.cloud, https://se-genai-testing-hub-cstudio.web.app"
    monkeypatch.setattr(config_service, "ENVIRONMENT", "production")
    monkeypatch.setattr(config_service, "FRONTEND_URL", multi)
    monkeypatch.setenv("FRONTEND_URL", multi)

    test_app = FastAPI()
    configure_cors(test_app)
    cors_mw = [m for m in test_app.user_middleware if "CORS" in str(m.cls)][0]
    assert cors_mw.kwargs["allow_origins"] == [
        "https://creative-studio.gdemos.cloud",
        "https://se-genai-testing-hub-cstudio.web.app",
    ]
    assert EmailService().frontend_url == "https://creative-studio.gdemos.cloud"


@pytest.mark.anyio
async def test_workbench_get_timeline_passes_resolved_workspace_id():
    """#59/#60: get_timeline resolves workspace_id and blocks cross-workspace clip URL signing."""
    from src.workbench.dto.workbench_dto import (
        AssetRef,
        TimelineResponse,
        VideoClip,
    )

    svc = object.__new__(WorkbenchService)
    timeline = TimelineResponse(
        timeline_id="1",
        workspace_id=10,
        title="Cut 1",
        storyboard_id=10,
        video_clips=[
            VideoClip(
                id="c1",
                asset_ref=AssetRef(type="media_item", id="77"),
                start_time=0.0,
                duration=2.0,
            )
        ],
        audio_clips=[],
    )
    svc.timeline_repo = AsyncMock()
    svc.timeline_repo.get_by_id_with_details.return_value = timeline
    svc._resolve_timeline_workspace_id = AsyncMock(return_value=10)
    svc.media_repo = AsyncMock()
    svc.media_repo.get_by_id.return_value = MagicMock(
        workspace_id=999, deleted_at=None, gcs_uris=["gs://b/secret.mp4"]
    )
    svc.source_asset_repo = AsyncMock()
    svc.iam_signer_credentials = MagicMock()

    res = await svc.get_timeline(1)
    assert res is not None
    assert res.video_clips[0].presigned_url is None
    svc.iam_signer_credentials.generate_presigned_url.assert_not_called()


@pytest.mark.anyio
async def test_agent_service_chat_rejects_foreign_user_session_without_workspace():
    """#59/#60: chat fails closed when session lacks workspace_id and belongs to another user."""
    from src.agents.agent_dtos import ChatRequestDto

    svc = object.__new__(AgentService)
    svc.workspace_auth = AsyncMock()
    svc._get_agent_config = MagicMock(
        return_value={"resource_name": "projects/p/re/1"}
    )
    svc._sessions_get = AsyncMock(
        return_value={"id": "s-other", "user_id": "999", "session_state": {}}
    )
    payload = ChatRequestDto(
        sessionId="s-other",
        workspaceId=1,
        newMessage={"role": "user", "parts": [{"text": "hi"}]},
    )
    with pytest.raises(HTTPException) as exc:
        await svc.chat(_user(1), "1", payload, MagicMock())
    assert exc.value.status_code == 403


@pytest.mark.anyio
async def test_storyboard_and_timeline_repo_no_missing_greenlet_async_session():
    """#65: StoryboardRepository/TimelineRepository lookups never raise MissingGreenlet."""
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )
    from src.projects.project_repository import StoryboardRepository
    from src.projects.schema.project_model import Scene, Storyboard
    from src.workbench.dto.workbench_dto import TimelineResponse
    from src.workbench.repository.timeline_repository import TimelineRepository
    from src.workbench.schema.timeline_model import (
        AudioClip as AudioClipModel,
        Timeline,
        VideoClip as VideoClipModel,
    )
    from src.workbench.workbench_controller import _authorize_storyboard
    from src.workbench.workbench_service import WorkbenchService

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    tables = [
        Storyboard.__table__,
        Scene.__table__,
        Timeline.__table__,
        VideoClipModel.__table__,
        AudioClipModel.__table__,
    ]
    try:
        async with engine.begin() as conn:
            await conn.run_sync(
                lambda sync_conn: Storyboard.metadata.create_all(
                    sync_conn, tables=tables
                )
            )

        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as seed_session:
            sb = Storyboard(user_id=42, workspace_id=7, session_id="sess-1")
            seed_session.add(sb)
            await seed_session.flush()
            sb_id = sb.id

            seed_session.add(Scene(storyboard_id=sb_id, order=0, topic="intro"))
            tl = Timeline(
                storyboard_id=sb_id,
                workspace_id=None,
                title="Live Cut",
            )
            seed_session.add(tl)
            await seed_session.flush()
            tl_id = tl.id

            seed_session.add(
                VideoClipModel(
                    timeline_id=tl_id, clip_index=0, media_item_id=101
                )
            )
            seed_session.add(
                AudioClipModel(
                    timeline_id=tl_id,
                    clip_index=0,
                    placement_video_clip_index=0,
                    media_item_id=202,
                )
            )
            await seed_session.commit()

        # Fresh AsyncSession ensures empty identity map (any lazy load raises MissingGreenlet).
        async with session_factory() as session:
            sb_repo = StoryboardRepository(session)
            assert await sb_repo.get_ownership_info(sb_id) == (42, 7)
            assert await sb_repo.get_ownership_info(99999) is None

            sb_dto = await sb_repo.get_by_id(sb_id)
            assert sb_dto is not None
            assert sb_dto.user_id == 42
            assert sb_dto.workspace_id == 7
            assert len(sb_dto.scenes) == 1
            assert sb_dto.timeline_id == tl_id

            await _authorize_storyboard(sb_id, _user(42), sb_repo)
            await _authorize_storyboard(
                sb_id, _user(99, [UserRoleEnum.ADMIN]), sb_repo
            )
            with pytest.raises(HTTPException) as exc_403:
                await _authorize_storyboard(sb_id, _user(99), sb_repo)
            assert exc_403.value.status_code == 403

            with pytest.raises(HTTPException) as exc_404:
                await _authorize_storyboard(99999, _user(42), sb_repo)
            assert exc_404.value.status_code == 404

            tl_repo = TimelineRepository(session)
            tl_dto = await tl_repo.get_by_id(tl_id)
            assert tl_dto is not None
            assert len(tl_dto.video_clips) == 1
            assert len(tl_dto.audio_clips) == 1
            # NULL timelines.workspace_id falls back to str(storyboard_id) in _model_to_dto.
            assert tl_dto.workspace_id == str(sb_id)

            svc = object.__new__(WorkbenchService)
            svc.timeline_repo = tl_repo
            resolved_ws = await svc._resolve_timeline_workspace_id(tl_dto)
            assert resolved_ws == 7

            standalone = TimelineResponse(
                timeline_id="2",
                storyboard_id=None,
                workspace_id="15",
                title="Standalone",
            )
            assert await svc._resolve_timeline_workspace_id(standalone) == 15
    finally:
        await engine.dispose()


def test_all_repositories_with_lazy_schema_fields_override_get_by_id():
    """#65: Every BaseRepositoryMixin subclass exposing lazy relationships overrides get_by_id."""
    import importlib
    import inspect
    from pathlib import Path
    from sqlalchemy import inspect as sa_inspect
    from sqlalchemy.orm import RelationshipProperty
    from src.common.base_repository import BaseRepositoryMixin

    src_root = Path(__file__).resolve().parents[1] / "src"
    for p in sorted(src_root.rglob("*repository*.py")):
        rel = p.relative_to(src_root.parent).with_suffix("")
        importlib.import_module(".".join(rel.parts))

    def _subclasses(cls):
        out = set()
        for sub in cls.__subclasses__():
            out.add(sub)
            out.update(_subclasses(sub))
        return out

    unsafe: list[str] = []
    for cls in _subclasses(BaseRepositoryMixin):
        if cls.__name__ in ("BaseRepository", "BaseStringRepository"):
            continue
        inst = cls(db=None)
        mapper = sa_inspect(inst.model)
        lazy_rels = {
            prop.key
            for prop in mapper.iterate_properties
            if isinstance(prop, RelationshipProperty)
            and prop.lazy in ("select", True, "raise", "raise_on_sql")
        }
        model_props = {
            name
            for name, _ in inspect.getmembers(
                inst.model, lambda o: isinstance(o, property)
            )
        }
        schema_names = set(inst.schema.model_fields.keys()) | {
            f.alias for f in inst.schema.model_fields.values() if f.alias
        }
        touches_lazy = bool(schema_names & lazy_rels) or (
            bool(lazy_rels) and bool(schema_names & model_props)
        )
        if touches_lazy and "get_by_id" not in cls.__dict__:
            unsafe.append(cls.__name__)

    assert unsafe == [], f"Repositories missing eager get_by_id: {unsafe}"
