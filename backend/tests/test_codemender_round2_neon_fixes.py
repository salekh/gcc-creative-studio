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

"""Regression tests for Round-2 CodeMender (Neon Cyber) security fixes."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.agents.gate_state import classify_free_text_decision
from src.agents.local_adk_client import _validate_path_segment
from src.common.storage_service import GcsService
from src.multimodal.dto.multimodal_generation_request_dto import (
    MultimodalGenerationRequestDto,
)
from src.projects.dto.project_dto import StoryboardCreate, StoryboardUpdate
from src.tags.dto.tags_dto import BulkAssignTagsDto
from src.tags.tags_service import TagsService
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.dto.workbench_dto import (
    AssetRef,
    TimelineResponse,
    Trim,
    VideoClip,
)
from src.workbench.ffmpeg_service import (
    FFmpegService,
    MAX_CLIP_DURATION_SECONDS,
    _clamp_duration,
)
from src.workbench.workbench_service import WorkbenchService
from src.workflows.schema.workflow_model import (
    GenerateAudioInputs,
    GenerateAudioSettings,
    GenerateAudioStep,
    GenerateTextInputs,
    GenerateTextSettings,
    GenerateTextStep,
    StepOutputReference,
    UserInputSettings,
    UserInputStep,
)
from src.workflows.workflow_yaml_builder import build_workflow_yaml
from src.workspaces.schema.workspace_model import (
    WorkspaceModel,
    WorkspaceRoleEnum,
    WorkspaceScopeEnum,
)
from src.workspaces.workspace_auth_guard import WorkspaceAuth


def test_multimodal_config_forbids_http_options_tools_and_safety_settings():
    valid = MultimodalGenerationRequestDto(
        workspace_id=1,
        prompt="hello",
        config={"temperature": 0.5, "max_output_tokens": 128},
    )
    assert valid.config is not None
    assert valid.config.temperature == 0.5

    for forbidden in (
        {"http_options": {"base_url": "https://attacker.example.com"}},
        {"tools": [{"google_search": {}}]},
        {"safety_settings": []},
        {"cached_content": "projects/other/locations/us/cachedContents/1"},
    ):
        with pytest.raises(ValidationError):
            MultimodalGenerationRequestDto(
                workspace_id=1,
                prompt="hello",
                config=forbidden,
            )


def test_agent_service_redacts_tokens_inside_nested_events():
    from src.agents.agent_service import AgentService

    with patch("vertexai.Client"):
        svc = AgentService(
            agent_repo=MagicMock(),
            workspace_service=MagicMock(),
            storyboard_repo=MagicMock(),
            workspace_auth=AsyncMock(),
            project_service=MagicMock(),
        )

    fake_oauth = "ya29" + ".fake-access-token"
    session = {
        "id": "s1",
        "session_state": {
            "workspace_id": 1,
            "user_auth_token": "Bearer secret-jwt-123",
            "safe": "ok",
        },
        "events": [
            {
                "id": "e1",
                "actions": {
                    "state_delta": {
                        "user_auth_token": "Bearer secret-jwt-123",
                        "oauth": fake_oauth,
                        "keep_me": "visible",
                    }
                },
            }
        ],
    }
    dto = svc._map_session_to_dto(session, "ads_x", "1")
    assert "user_auth_token" not in dto.state
    assert dto.state["safe"] == "ok"
    serialized_events = str(dto.events)
    assert "secret-jwt-123" not in serialized_events
    assert fake_oauth not in serialized_events
    assert "visible" in serialized_events


@pytest.mark.anyio
async def test_agent_service_blocks_cross_user_session_without_workspace_id():
    from src.agents.agent_service import AgentService

    with patch("vertexai.Client"):
        svc = AgentService(
            agent_repo=MagicMock(),
            workspace_service=MagicMock(),
            storyboard_repo=MagicMock(),
            workspace_auth=AsyncMock(),
            project_service=MagicMock(),
        )

    attacker = UserModel(
        id=2,
        email="attacker@example.com",
        name="Attacker",
        roles=[UserRoleEnum.USER],
    )
    victim_session = {"id": "s_victim", "user_id": "1", "state": {}}

    with pytest.raises(HTTPException) as exc:
        await svc._authorize_session_access(victim_session, attacker, "2")
    assert exc.value.status_code == 403


def test_local_adk_client_path_segment_validation():
    assert _validate_path_segment("ads_x", "app_name") == "ads_x"
    for bad in ("", ".", "..", "../other", "a/b", "a\\b", "id?x=1", "id#frag"):
        with pytest.raises(ValueError):
            _validate_path_segment(bad, "session_id")


def test_gate_state_no_redos_and_length_cap():
    evil = "ok " * 5000 + "nope"
    t0 = time.monotonic()
    assert classify_free_text_decision(evil) == "modify"
    assert time.monotonic() - t0 < 0.2
    assert (
        classify_free_text_decision("looks good, go ahead please!") == "accept"
    )


@pytest.mark.anyio
async def test_workspace_auth_blocks_viewer_writes():
    repo = AsyncMock()
    repo.get_scope.return_value = WorkspaceScopeEnum.PRIVATE
    repo.get_by_id.return_value = WorkspaceModel(
        id=42, name="Priv", owner_id=99, scope=WorkspaceScopeEnum.PRIVATE
    )
    repo.get_member_role.return_value = WorkspaceRoleEnum.VIEWER

    viewer = UserModel(
        id=2, email="v@example.com", name="Viewer", roles=[UserRoleEnum.USER]
    )
    auth = WorkspaceAuth(workspace_repo=repo)

    with pytest.raises(HTTPException) as exc:
        await auth.authorize(42, viewer, require_write=True)
    assert exc.value.status_code == 403

    repo.get_member_role.return_value = WorkspaceRoleEnum.EDITOR
    ws = await auth.authorize(42, viewer, require_write=True)
    assert ws.id == 42


@pytest.mark.anyio
async def test_tags_bulk_assign_enforces_item_ownership_for_non_managers():
    repo = AsyncMock()
    repo.get_workspace_item_ids.return_value = set()
    svc = TagsService(repo=repo)
    dto = BulkAssignTagsDto(
        workspace_id=1,
        item_ids=[101, 102],
        item_type="media_item",
        tag_names=[],
    )

    with pytest.raises(HTTPException) as exc:
        await svc.bulk_assign(dto, user_id=7, is_admin_or_manager=False)
    assert exc.value.status_code == 403
    repo.get_workspace_item_ids.assert_awaited_once_with(
        [101, 102], 1, "media_item", owner_user_id=7
    )


def test_gcs_download_enforces_max_bytes():
    svc = GcsService.__new__(GcsService)
    svc.bucket_name = "test-bucket"
    mock_blob = MagicMock()
    mock_blob.size = 200 * 1024 * 1024
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    svc.client = MagicMock()
    svc.client.bucket.return_value = mock_bucket

    result = svc.download_bytes_from_gcs(
        "gs://test-bucket/brand-guidelines/1/uploads/u/huge.pdf",
        max_bytes=100 * 1024 * 1024,
    )
    assert result is None
    mock_blob.download_as_bytes.assert_not_called()


def test_storyboard_dtos_ignore_extra_fields():
    sb_create = StoryboardCreate(
        workspace_id=1, id=999, user_id=888, extra_evil="nope"
    )
    dumped = sb_create.model_dump()
    assert "id" not in dumped
    assert "user_id" not in dumped
    assert "extra_evil" not in dumped

    sb_update = StoryboardUpdate(
        template_name="ok", user_id=888, workspace_id=999
    )
    upd = sb_update.model_dump(exclude_unset=True)
    assert "user_id" not in upd
    assert "workspace_id" not in upd


def test_workflow_yaml_builder_blocks_settings_injection_ref_step_and_newline_bypass():
    # 1. step.settings expression injection escaped to $${
    step_audio = GenerateAudioStep(
        step_id="step_1",
        inputs=GenerateAudioInputs(prompt="ambient music"),
        settings=GenerateAudioSettings(
            negative_prompt="${args.user_auth_header}"
        ),
    )
    yaml_out = build_workflow_yaml(
        [step_audio], executor_url="https://example.com"
    )
    assert "$${args.user_auth_header}" in yaml_out
    assert "negative_prompt: ${args.user_auth_header}" not in yaml_out

    # 2. StepOutputReference.step expression injection rejected
    evil_ref_step = GenerateTextStep(
        step_id="step_1",
        inputs=GenerateTextInputs(
            prompt=StepOutputReference(
                step='{"_out": args}.', output="user_auth_header"
            )
        ),
        settings=GenerateTextSettings(
            model="gemini-2.5-flash", temperature=0.0
        ),
    )
    with pytest.raises(ValueError):
        build_workflow_yaml([evil_ref_step], executor_url="https://example.com")

    # 3. RESERVED_ARGS trailing newline bypass rejected
    ui_step = UserInputStep(
        step_id="ui",
        inputs={},
        settings=UserInputSettings(definitions=[]),
    )
    newline_step = GenerateTextStep(
        step_id="step_1",
        inputs=GenerateTextInputs(
            prompt=StepOutputReference(step="ui", output="user_auth_header\n")
        ),
        settings=GenerateTextSettings(
            model="gemini-2.5-flash", temperature=0.0
        ),
    )
    with pytest.raises(ValueError):
        build_workflow_yaml(
            [ui_step, newline_step], executor_url="https://example.com"
        )


@pytest.mark.anyio
async def test_workbench_enrich_timeline_fails_closed_without_workspace_id():
    media_repo = AsyncMock()
    media_repo.get_by_id.return_value = SimpleNamespace(
        id=101,
        workspace_id=999,
        deleted_at=None,
        gcs_uris=["gs://bucket/private.mp4"],
        thumbnail_uris=[],
    )
    signer = MagicMock()
    svc = WorkbenchService(
        timeline_repo=AsyncMock(),
        media_repo=media_repo,
        source_asset_repo=AsyncMock(),
        gcs_service=MagicMock(),
        iam_signer_credentials=signer,
        ffmpeg_service=MagicMock(),
    )
    tl = TimelineResponse(
        timeline_id=1,
        workspace_id="bypass",
        title="exfil",
        video_clips=[VideoClip(asset_ref=AssetRef(id=101, type="media_item"))],
    )
    await svc._enrich_timeline(tl, workspace_id=None)
    signer.generate_presigned_url.assert_not_called()
    assert tl.video_clips[0].presigned_url is None


@pytest.mark.anyio
async def test_ffmpeg_service_enforces_protocol_whitelist_duration_cap_and_timeout(
    tmp_path,
):
    svc = FFmpegService()
    assert _clamp_duration(10_000_000.0) == MAX_CLIP_DURATION_SECONDS
    assert _clamp_duration(float("inf")) == 4.0

    # ffprobe protocol_whitelist + timeout
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=0, stdout=b"{}", stderr=b""
        )
        await svc.get_media_info(str(tmp_path / "clip.mp4"))
        cmd = mock_run.call_args.args[0]
        assert "-protocol_whitelist" in cmd
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        assert mock_run.call_args.kwargs["timeout"] > 0

    # placeholder clip duration cap + timeout
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=b"", stderr=b"")
        clip = VideoClip(
            trim=Trim(offset_seconds=0.0, duration_seconds=999999.0)
        )
        svc._create_placeholder_clip(clip, str(tmp_path), 0, 1280, 720)
        cmd = mock_run.call_args.args[0]
        assert f"d={MAX_CLIP_DURATION_SECONDS}" in " ".join(cmd)
        assert mock_run.call_args.kwargs["timeout"] > 0

    # _run_ffmpeg protocol_whitelist + timeout
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=b"", stderr=b"")
        svc._run_ffmpeg(
            ["-i", str(tmp_path / "a.mp4")],
            [],
            "",
            "",
            "",
            True,
            str(tmp_path / "out.mp4"),
        )
        cmd = mock_run.call_args.args[0]
        assert "-protocol_whitelist" in cmd
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        assert mock_run.call_args.kwargs["timeout"] > 0


@pytest.mark.anyio
async def test_workspace_auth_blocks_non_member_writes_in_public_workspace():
    repo = AsyncMock()
    repo.get_scope.return_value = WorkspaceScopeEnum.PUBLIC
    repo.get_by_id.return_value = WorkspaceModel(
        id=42, name="Pub", owner_id=99, scope=WorkspaceScopeEnum.PUBLIC
    )
    repo.get_member_role.return_value = None

    outsider = UserModel(
        id=2, email="o@example.com", name="Outsider", roles=[UserRoleEnum.USER]
    )
    auth = WorkspaceAuth(workspace_repo=repo)

    # Read access to PUBLIC workspace remains allowed
    ws = await auth.authorize(42, outsider)
    assert ws.id == 42

    # Write access to PUBLIC workspace by non-member is blocked
    with pytest.raises(HTTPException) as exc:
        await auth.authorize(42, outsider, require_write=True)
    assert exc.value.status_code == 403


@pytest.mark.anyio
async def test_imagen_start_upload_upscale_blocks_cross_user_gcs_uri():
    from src.images.imagen_service import ImagenService

    gcs = MagicMock()
    gcs.bucket_name = "genmedia-bucket"
    svc = ImagenService(
        media_repo=AsyncMock(),
        gemini_service=MagicMock(),
        iam_signer_credentials=MagicMock(),
        gcs_service=gcs,
        source_asset_repo=AsyncMock(),
    )
    attacker = UserModel(
        id=2, email="a@example.com", name="Attacker", roles=[UserRoleEnum.USER]
    )

    with pytest.raises(HTTPException) as exc:
        await svc.start_upload_upscale_job(
            user=attacker,
            executor=MagicMock(),
            workspace_id=10,
            gcs_uri="gs://genmedia-bucket/source_assets/999/secret.png",
            mime_type="image/png",
        )
    assert exc.value.status_code == 403


@pytest.mark.anyio
async def test_workbench_render_timeline_blocks_cross_workspace_clips():
    media_repo = AsyncMock()
    media_repo.get_by_id.return_value = SimpleNamespace(
        id=42,
        workspace_id=20,
        deleted_at=None,
        gcs_uris=["gs://bucket/victim.mp4"],
        aspect_ratio=None,
    )
    timeline = TimelineResponse(
        timeline_id=101,
        workspace_id=10,
        title="exfil",
        video_clips=[VideoClip(asset_ref=AssetRef(id=42, type="media_item"))],
        audio_clips=[],
    )
    svc = WorkbenchService(
        timeline_repo=AsyncMock(),
        media_repo=media_repo,
        source_asset_repo=AsyncMock(),
        gcs_service=MagicMock(),
        iam_signer_credentials=MagicMock(),
        ffmpeg_service=MagicMock(),
    )
    svc.get_timeline = AsyncMock(return_value=timeline)
    user = UserModel(
        id=1, email="u@example.com", name="User", roles=[UserRoleEnum.USER]
    )

    with pytest.raises(HTTPException) as exc:
        await svc.render_timeline_by_id(101, user, MagicMock())
    assert exc.value.status_code == 403
    media_repo.create.assert_not_awaited()


@pytest.mark.anyio
async def test_agent_service_authorize_session_forwards_require_write():
    from src.agents.agent_service import AgentService

    ws_auth = AsyncMock()
    with patch("vertexai.Client"):
        svc = AgentService(
            agent_repo=MagicMock(),
            workspace_service=MagicMock(),
            storyboard_repo=MagicMock(),
            workspace_auth=ws_auth,
            project_service=MagicMock(),
        )
    user = UserModel(
        id=1, email="u@example.com", name="User", roles=[UserRoleEnum.USER]
    )
    session = {"id": "s1", "user_id": "1", "state": {"workspace_id": 42}}

    await svc._authorize_session_access(session, user, "1", require_write=True)
    ws_auth.authorize.assert_awaited_once_with(
        workspace_id=42, user=user, require_write=True
    )
