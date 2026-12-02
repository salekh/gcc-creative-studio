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
"""Tests for the shared base DTO enums."""

from enum import Enum

import pytest

from src.common.base_dto import (
    GenerationModelEnum,
    normalize_retired_text_model,
)


def test_generation_model_enum_resolves_argon_model_id():
    """The Argon model ID string maps to its enum member."""
    model = GenerationModelEnum("gemini-4-argon")
    assert model is GenerationModelEnum.GEMINI_4_ARGON


def test_generation_model_enum_resolves_hydrogen_model_id():
    """The Hydrogen model ID string maps to its enum member."""
    model = GenerationModelEnum("gemini-4-hydrogen")
    assert model is GenerationModelEnum.GEMINI_4_HYDROGEN


def test_generation_model_enum_resolves_neon_model_id():
    """The Neon model ID string maps to its enum member and requires global endpoint."""
    model = GenerationModelEnum("gemini-4-neon")
    assert model is GenerationModelEnum.GEMINI_4_NEON
    assert model.requires_global_endpoint is True
    assert (
        GenerationModelEnum.GEMINI_4_HYDROGEN.requires_global_endpoint is True
    )
    assert GenerationModelEnum.GEMINI_4_ARGON.requires_global_endpoint is True


@pytest.mark.parametrize(
    ("raw_model", "expected"),
    [
        ("gemini-2.5-pro", "gemini-4-argon"),
        (GenerationModelEnum.GEMINI_2_5_PRO, "gemini-4-argon"),
        ("gemini-2.5-flash", "gemini-4-hydrogen"),
        (GenerationModelEnum.GEMINI_2_5_FLASH, "gemini-4-hydrogen"),
        ("gemini-4-argon", "gemini-4-argon"),
        ("gemini-4-hydrogen", "gemini-4-hydrogen"),
        ("gemini-4-neon", "gemini-4-neon"),
        ("gemini-3.8-flash", "gemini-3.8-flash"),
        (GenerationModelEnum.GEMINI_3_5_FLASH, "gemini-3.5-flash"),
        ("gemini-2.5-flash-image", "gemini-2.5-flash-image"),
        ("gemini-2.5-flash-tts", "gemini-2.5-flash-tts"),
    ],
)
def test_normalize_retired_text_model_returns_plain_str(raw_model, expected):
    """Retired Gemini 2.5 text IDs map to Gemini 4 and all outputs are plain strs."""
    normalized = normalize_retired_text_model(raw_model)
    assert normalized == expected
    assert isinstance(normalized, str)
    assert not isinstance(normalized, Enum)


@pytest.mark.anyio
async def test_gemini_4_neon_and_hydrogen_thinking_level_support():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch

    from src.multimodal.dto.multimodal_generation_request_dto import (
        MultimodalGenerationRequestDto,
    )
    from src.multimodal.gemini_service import GeminiService
    from src.workflows.schema.workflow_model import GenerateTextSettings
    from src.workflows_executor.workflows_executor_service import (
        WorkflowsExecutorService,
    )

    # Multimodal DTO & service accept gemini-4-neon with thinking_level XHIGH/HIGH
    for model_id in ("gemini-4-neon", "gemini-4-hydrogen"):
        req = MultimodalGenerationRequestDto(
            workspace_id=1,
            prompt="Summarize",
            model=model_id,
            config={"thinking_config": {"thinking_level": "XHIGH"}},
        )
        assert req.model.value == model_id

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="ok"
    )
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="ok-multi")
    )
    with patch(
        "src.multimodal.gemini_service.GeminiModelSetup.init",
        return_value=mock_client,
    ):
        svc = GeminiService()
        assert (
            svc.generate_text(
                "hi", model_id="gemini-4-neon", thinking_level="xhigh"
            )
            == "ok"
        )
        cfg = mock_client.models.generate_content.call_args.kwargs["config"]
        assert str(cfg.thinking_config.thinking_level.value) == "XHIGH"

        out = await svc.generate_multimodal(
            MultimodalGenerationRequestDto(
                workspace_id=1,
                prompt="hi",
                model="gemini-4-neon",
                config={"thinking_config": {"thinking_level": "HIGH"}},
            )
        )
        assert out == "ok-multi"

    # Workflow GenerateTextSettings normalizes thinking_level
    settings = GenerateTextSettings(
        model="gemini-4-neon", temperature=0.2, thinking_level="xhigh"
    )
    assert settings.model == "gemini-4-neon"
    assert settings.thinking_level == "XHIGH"

    # WorkflowsExecutorService._stream_text reroutes regional client to global for Gemini 4
    executor = object.__new__(WorkflowsExecutorService)
    regional = MagicMock()
    regional._api_client = SimpleNamespace(location="us-central1")
    executor.genai_client = regional
    global_client = MagicMock()
    global_client.models.generate_content_stream.return_value = [
        SimpleNamespace(text="global-ok", candidates=[])
    ]
    with patch(
        "src.workflows_executor.workflows_executor_service.GenAIModelSetup.get_global_client",
        return_value=global_client,
    ) as mock_get_global:
        text = await executor._stream_text("gemini-4-neon", [], MagicMock())
    assert text == "global-ok"
    mock_get_global.assert_called_once()
    regional.models.generate_content_stream.assert_not_called()

    # Frontend model-config.ts includes Gemini 4 Neon
    repo_root = Path(__file__).resolve().parents[3]
    ts_src = (
        repo_root
        / "frontend"
        / "src"
        / "app"
        / "common"
        / "config"
        / "model-config.ts"
    ).read_text(encoding="utf-8")
    assert "value: 'gemini-4-neon'" in ts_src
    assert "viewValue: 'Gemini 4 Neon'" in ts_src
