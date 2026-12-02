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
"""Tests for GET /api/agent/runtime-info, Lyria 3 Pro defaults, and FFmpeg CRF 18."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agents.agent_controller import _extract_short_engine_id, router
from src.audios.dto.create_audio_dto import CreateAudioDto
from src.auth.auth_guard import get_current_user
from src.common.base_dto import GenerationModelEnum
from src.config.config_service import ConfigService
from src.users.user_model import UserModel
from src.workbench.ffmpeg_service import FFmpegService
from src.workflows.schema.workflow_model import GenerateAudioSettings


def _make_runtime_info_app(authenticated: bool = True) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    if authenticated:
        app.dependency_overrides[get_current_user] = lambda: UserModel(
            id=1, email="test@example.com", name="Test User", roles=["user"]
        )
    return app


def test_runtime_info_returns_active_models_and_short_engine_id():
    app = _make_runtime_info_app(authenticated=True)
    client = TestClient(app)

    with patch(
        "src.agents.agent_controller.config_service.AGENT_ENGINE_RESOURCE_NAME",
        "projects/728367770222/locations/us-central1/reasoningEngines/7614240343017390080",
    ):
        resp = client.get("/api/agent/runtime-info")

    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "narrative_llm": "gemini-4-neon (xhigh)",
        "narrative_fallback": "gemini-4-hydrogen (xhigh \u2192 high)",
        "image_model": "gemini-nano-banana-2.1",
        "image_resolution": "2K",
        "video_model": "gemini-omni-1.2-flash",
        "music_model": "lyria-3-pro-preview",
        "tts_model": "gemini-3.1-flash-tts-preview",
        "agent_engine_id": "7614240343017390080",
    }
    assert "728367770222" not in resp.text
    assert "projects/" not in resp.text


def test_runtime_info_requires_authentication():
    app = _make_runtime_info_app(authenticated=False)
    client = TestClient(app)

    resp = client.get("/api/agent/runtime-info")
    assert resp.status_code in (401, 403)


def test_extract_short_engine_id_handles_empty_and_non_numeric():
    assert _extract_short_engine_id("") is None
    assert _extract_short_engine_id(None) is None
    assert _extract_short_engine_id("projects/1/reasoningEngines/abc") is None
    assert (
        _extract_short_engine_id(
            "projects/1/locations/us-central1/reasoningEngines/99887766/"
        )
        == "99887766"
    )


def test_lyria_3_pro_preview_is_default_and_accepts_optional_params():
    dto = CreateAudioDto(
        prompt="Gentle acoustic nylon guitar bed, instrumental",
        workspace_id=1,
    )
    assert dto.model is GenerationModelEnum.LYRIA_3_PRO_PREVIEW

    # seed, negative_prompt, and sample_count (1..4) must not trigger HTTP 422.
    dto_full = CreateAudioDto(
        prompt="Warm strings underscore",
        workspace_id=1,
        model="lyria-3-pro-preview",
        negative_prompt="heavy drums, vocals",
        seed=42,
        sample_count=2,
    )
    assert dto_full.model is GenerationModelEnum.LYRIA_3_PRO_PREVIEW
    assert dto_full.seed == 42
    assert dto_full.sample_count == 2

    cfg = ConfigService(_env_file=None, PROJECT_ID="test-proj")
    assert cfg.LYRIA_MODEL_VERSION == "lyria-3-pro-preview"
    assert GenerateAudioSettings().model == "lyria-3-pro-preview"


def test_ffmpeg_run_uses_veryfast_crf_18_and_faststart():
    svc = FFmpegService()
    with patch("src.workbench.ffmpeg_service.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=b"", stderr=b"")
        svc._run_ffmpeg(
            video_input_params=["-i", "in.mp4"],
            audio_input_params=[],
            filter_complex="",
            video_output_stream="",
            audio_output_stream="",
            has_video=True,
            output_path="out.mp4",
        )

    cmd = mock_run.call_args[0][0]
    assert "ultrafast" not in cmd
    assert cmd[cmd.index("-preset") + 1] == "veryfast"
    assert cmd[cmd.index("-crf") + 1] == "18"
    assert cmd[cmd.index("-movflags") + 1] == "+faststart"
    assert cmd[cmd.index("-c:v") + 1] == "libx264"
    assert cmd[cmd.index("-threads") + 1] == "1"


def test_frontend_lyria_3_pro_defaults_and_telemetry_pill_present():
    repo_root = Path(__file__).resolve().parents[3]
    audio_state = (
        repo_root / "frontend/src/app/services/audio-state.service.ts"
    ).read_text(encoding="utf-8")
    assert "DEFAULT_LYRIA_MODEL = 'lyria-3-pro-preview'" in audio_state

    audio_step = (
        repo_root
        / "frontend/src/app/workflows/workflow-editor/step-components/step-configs/generate-audio-step.config.ts"
    ).read_text(encoding="utf-8")
    assert "defaultValue: 'lyria-3-pro-preview'" in audio_step

    model_cfg = (
        repo_root / "frontend/src/app/common/config/model-config.ts"
    ).read_text(encoding="utf-8")
    assert model_cfg.index("'lyria-3-pro-preview'") < model_cfg.index(
        "'lyria-002'"
    )

    chat_html = (
        repo_root
        / "frontend/src/app/workbench/components/chat-interface/chat-interface.component.html"
    ).read_text(encoding="utf-8")
    assert "model-telemetry-pill" in chat_html
    assert "model-telemetry-popover" in chat_html
    assert "telemetryPillLabel()" in chat_html
