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
"""Unit tests for Gemini Nano Banana 2.1 support across DTO, routing, and service."""

from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from src.common.base_dto import AspectRatioEnum, GenerationModelEnum
from src.common.request_context import is_agent_request
from src.common.schema.genai_model_setup import GenAIModelSetup
from src.images.dto.create_imagen_dto import CreateImagenDto
from src.images.dto.upscale_imagen_dto import UpscaleImagenDto
from src.images.imagen_service import (
    _process_image_in_background,
    gemini_generate_image,
)
from src.multimodal.rewriters import (
    RANDOM_IMAGE_PROMPT_TEMPLATE,
    REWRITE_IMAGE_JSON_PROMPT_TEMPLATE,
    REWRITE_IMAGE_TEXT_PROMPT_TEMPLATE,
)
from src.users.user_model import UserModel


def test_nano_banana_2_1_enum_and_capabilities():
    model = GenerationModelEnum("gemini-nano-banana-2.1")
    assert model is GenerationModelEnum.GEMINI_NANO_BANANA_2_1
    assert model.is_gemini_image_model is True
    assert model.requires_global_endpoint is True
    assert model.default_image_resolution == "2K"
    assert model.max_total_inputs == 14
    # Video-only capability helpers must stay false / 0 for image models.
    assert model.max_reference_images == 0
    assert model.is_gemini_omni_model is False
    assert model.supports_video_extension is False

    expected_ratios = {
        AspectRatioEnum.RATIO_1_1,
        AspectRatioEnum.RATIO_3_4,
        AspectRatioEnum.RATIO_4_3,
        AspectRatioEnum.RATIO_2_3,
        AspectRatioEnum.RATIO_3_2,
        AspectRatioEnum.RATIO_4_5,
        AspectRatioEnum.RATIO_5_4,
        AspectRatioEnum.RATIO_9_16,
        AspectRatioEnum.RATIO_16_9,
        AspectRatioEnum.RATIO_21_9,
        AspectRatioEnum.RATIO_1_4,
        AspectRatioEnum.RATIO_4_1,
        AspectRatioEnum.RATIO_1_8,
        AspectRatioEnum.RATIO_8_1,
    }
    assert set(model.valid_aspect_ratios) == expected_ratios


def test_create_imagen_dto_defaults_to_nano_banana_2_1_at_2k():
    dto = CreateImagenDto(
        prompt="Weathered oak door in daylight", workspace_id=1
    )
    assert dto.generation_model is GenerationModelEnum.GEMINI_NANO_BANANA_2_1
    assert dto.resolution == "2K"


@pytest.mark.parametrize("resolution", ["1K", "2K", "4K"])
def test_create_imagen_dto_preserves_explicit_resolution_for_nb21(resolution):
    dto = CreateImagenDto(
        prompt="Weathered oak door in daylight",
        workspace_id=1,
        generation_model="gemini-nano-banana-2.1",
        resolution=resolution,
    )
    assert dto.resolution == resolution


def test_create_imagen_dto_preserves_1k_default_for_legacy_flash_image():
    dto = CreateImagenDto(
        prompt="Weathered oak door in daylight",
        workspace_id=1,
        generation_model="gemini-3.1-flash-image",
    )
    assert dto.resolution == "1K"


def test_create_imagen_dto_rejects_2k_for_flash_lite_even_without_inputs():
    with pytest.raises(ValidationError, match="only supports 1K resolution"):
        CreateImagenDto(
            prompt="Weathered oak door in daylight",
            workspace_id=1,
            generation_model="gemini-3.1-flash-lite-image",
            resolution="2K",
        )


def test_create_imagen_dto_nb21_accepts_14_inputs_and_rejects_15():
    dto_ok = CreateImagenDto(
        prompt="Combine references",
        workspace_id=1,
        generation_model="gemini-nano-banana-2.1",
        source_asset_ids=list(range(1, 15)),
        aspect_ratio="auto",
    )
    assert len(dto_ok.source_asset_ids or []) == 14
    assert dto_ok.resolution == "2K"

    with pytest.raises(ValidationError):
        CreateImagenDto(
            prompt="Too many references",
            workspace_id=1,
            generation_model="gemini-nano-banana-2.1",
            source_asset_ids=list(range(1, 15)),
            source_media_items=[
                {"media_item_id": 99, "media_index": 0, "role": "input"}
            ],
        )


@pytest.mark.parametrize("ratio", ["16:9", "21:9", "1:4", "4:1", "1:8", "8:1"])
def test_create_imagen_dto_nb21_extended_aspect_ratios(ratio):
    dto = CreateImagenDto(
        prompt="Coastal limestone wall",
        workspace_id=1,
        generation_model="gemini-nano-banana-2.1",
        aspect_ratio=ratio,
    )
    assert dto.aspect_ratio.value == ratio


def test_upscale_imagen_dto_accepts_nano_banana_2_1():
    dto = UpscaleImagenDto(
        generation_model="gemini-nano-banana-2.1",
        user_image="gs://bucket/input.png",
    )
    assert dto.generation_model is GenerationModelEnum.GEMINI_NANO_BANANA_2_1


def test_gemini_generate_image_nb21_defaults_2k_and_supports_4k():
    mock_gcs = MagicMock()
    mock_gcs.store_to_gcs.return_value = "gs://bucket/gemini_images/out"
    mock_client = MagicMock()
    mock_client._api_client = SimpleNamespace(location="global")

    final_part = SimpleNamespace(
        thought=None,
        inline_data=SimpleNamespace(data=b"final-bytes", mime_type="image/png"),
    )
    candidate = SimpleNamespace(
        grounding_metadata=None,
        content=SimpleNamespace(parts=[final_part]),
    )
    mock_client.models.generate_content.return_value = SimpleNamespace(
        candidates=[candidate]
    )

    result, _ = gemini_generate_image(
        gcs_service=mock_gcs,
        vertexai_client=mock_client,
        prompt="Test default 2K",
        model=GenerationModelEnum.GEMINI_NANO_BANANA_2_1,
        bucket_name="bucket",
        aspect_ratio="16:9",
        resolution=None,
    )
    assert result is not None
    cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert cfg.image_config.image_size == "2K"
    assert cfg.image_config.aspect_ratio == "16:9"

    gemini_generate_image(
        gcs_service=mock_gcs,
        vertexai_client=mock_client,
        prompt="Test explicit 4K",
        model=GenerationModelEnum.GEMINI_NANO_BANANA_2_1,
        bucket_name="bucket",
        aspect_ratio="16:9",
        resolution="4K",
    )
    cfg_4k = mock_client.models.generate_content.call_args.kwargs["config"]
    assert cfg_4k.image_config.image_size == "4K"


def test_gemini_generate_image_skips_thought_draft_image_parts():
    """Nano Banana 2.1 emits intermediate 1K thought=True images before the final 2K/4K render."""
    mock_gcs = MagicMock()
    mock_gcs.store_to_gcs.return_value = "gs://bucket/gemini_images/final"
    mock_client = MagicMock()
    mock_client._api_client = SimpleNamespace(location="global")

    thought_text = SimpleNamespace(thought=True, inline_data=None, text="plan")
    thought_1k_img = SimpleNamespace(
        thought=True,
        inline_data=SimpleNamespace(data=b"1k-draft", mime_type="image/png"),
    )
    final_2k_img = SimpleNamespace(
        thought=None,
        inline_data=SimpleNamespace(data=b"2k-final", mime_type="image/png"),
    )
    grounding = MagicMock()
    grounding.grounding_chunks = ["chunk-1"]
    grounding.model_dump.return_value = {"grounding_chunks": ["chunk-1"]}

    candidate = SimpleNamespace(
        grounding_metadata=grounding,
        content=SimpleNamespace(
            parts=[thought_text, thought_1k_img, final_2k_img]
        ),
    )
    mock_client.models.generate_content.return_value = SimpleNamespace(
        candidates=[candidate]
    )

    result, metadata = gemini_generate_image(
        gcs_service=mock_gcs,
        vertexai_client=mock_client,
        prompt="Test skipping thought draft",
        model=GenerationModelEnum.GEMINI_NANO_BANANA_2_1,
        bucket_name="bucket",
        resolution="2K",
    )

    assert result is not None
    assert metadata == {"grounding_chunks": ["chunk-1"]}
    assert mock_gcs.store_to_gcs.call_args.kwargs["contents"] == b"2k-final"


def test_gemini_generate_image_returns_none_when_only_thought_draft_present():
    mock_gcs = MagicMock()
    mock_client = MagicMock()
    mock_client._api_client = SimpleNamespace(location="global")
    thought_only = SimpleNamespace(
        thought=True,
        inline_data=SimpleNamespace(data=b"1k-draft", mime_type="image/png"),
    )
    mock_client.models.generate_content.return_value = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                grounding_metadata=None,
                content=SimpleNamespace(parts=[thought_only]),
            )
        ]
    )

    result, metadata = gemini_generate_image(
        gcs_service=mock_gcs,
        vertexai_client=mock_client,
        prompt="Thought only",
        model=GenerationModelEnum.GEMINI_NANO_BANANA_2_1,
        bucket_name="bucket",
        resolution="2K",
    )
    assert result is None
    assert metadata is None
    mock_gcs.store_to_gcs.assert_not_called()


def test_gemini_generate_image_reroutes_regional_client_to_global_for_nb21():
    mock_gcs = MagicMock()
    mock_gcs.store_to_gcs.return_value = "gs://bucket/gemini_images/global"
    regional_client = MagicMock()
    regional_client._api_client = SimpleNamespace(location="us-central1")
    global_client = MagicMock()
    global_client._api_client = SimpleNamespace(location="global")
    global_client.models.generate_content.return_value = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                grounding_metadata=None,
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            thought=None,
                            inline_data=SimpleNamespace(
                                data=b"global-bytes", mime_type="image/png"
                            ),
                        )
                    ]
                ),
            )
        ]
    )

    with patch(
        "src.images.imagen_service.GenAIModelSetup.get_global_client",
        return_value=global_client,
    ) as mock_get_global:
        result, _ = gemini_generate_image(
            gcs_service=mock_gcs,
            vertexai_client=regional_client,
            prompt="Force global endpoint",
            model=GenerationModelEnum.GEMINI_NANO_BANANA_2_1,
            bucket_name="bucket",
            resolution="2K",
        )

    assert result is not None
    mock_get_global.assert_called_once()
    regional_client.models.generate_content.assert_not_called()
    global_client.models.generate_content.assert_called_once()


def test_process_image_in_background_routes_nb21_to_global_and_skips_agent_rewrite():
    dto = CreateImagenDto(
        prompt="Exact Izumi prompt untouched",
        workspace_id=1,
        generation_model="gemini-nano-banana-2.1",
        enhance_prompt=True,
        metadata_generation_model=None,
    )
    user = UserModel(
        id=1, email="agent@example.com", name="Agent User", roles=["user"]
    )
    fake_result = MagicMock()
    fake_result.image.gcs_uri = "gs://bucket/gemini_images/nb21"
    fake_result.image.mime_type = "image/png"
    mock_global_client = MagicMock()

    mock_db_cm = AsyncMock()
    mock_db_cm.__aenter__.return_value = MagicMock()
    mock_db_factory = MagicMock(return_value=mock_db_cm)
    mock_worker_db = AsyncMock()
    mock_worker_db.__aenter__.return_value = mock_db_factory

    with (
        patch(
            "src.images.imagen_service.WorkerDatabase",
            return_value=mock_worker_db,
        ),
        patch("src.images.imagen_service.MediaRepository") as mock_media_cls,
        patch("src.images.imagen_service.SourceAssetRepository"),
        patch("src.images.imagen_service.UserRepository"),
        patch(
            "src.brand_guidelines.repository.brand_guideline_repository.BrandGuidelineRepository"
        ),
        patch("src.images.imagen_service.GeminiService") as mock_gemini_cls,
        patch("src.images.imagen_service.GcsService") as mock_gcs_cls,
        patch("src.images.imagen_service.IamSignerCredentials"),
        patch(
            "src.images.imagen_service.generate_image_thumbnail_from_gcs",
            return_value="gs://bucket/gemini_images/nb21_thumbnail",
        ),
        patch(
            "src.images.imagen_service.GenAIModelSetup.get_global_client",
            return_value=mock_global_client,
        ) as mock_get_global,
        patch(
            "src.images.imagen_service.GenAIModelSetup.init"
        ) as mock_regional_init,
        patch(
            "src.images.imagen_service.gemini_generate_image",
            return_value=(fake_result, None),
        ) as mock_gen,
    ):
        mock_media_repo = AsyncMock()
        mock_media_cls.return_value = mock_media_repo
        mock_gemini = AsyncMock()
        mock_gemini_cls.return_value = mock_gemini
        mock_gcs = MagicMock()
        mock_gcs.bucket_name = "bucket"
        mock_gcs_cls.return_value = mock_gcs

        _process_image_in_background(
            media_item_id=77,
            request_dto=dto,
            current_user=user,
            is_agent=True,
        )

    mock_get_global.assert_called_once()
    mock_regional_init.assert_not_called()
    mock_gemini.enhance_prompt_from_dto.assert_not_called()
    assert mock_gen.call_args.kwargs["prompt"] == "Exact Izumi prompt untouched"
    assert mock_gen.call_args.kwargs["resolution"] == "2K"
    assert mock_gen.call_args.kwargs["vertexai_client"] is mock_global_client
    assert is_agent_request.get() is False


def test_get_global_client_separates_agent_and_frontend_singletons():
    orig_global = GenAIModelSetup._global_client
    orig_global_agent = GenAIModelSetup._global_agent_client
    try:
        GenAIModelSetup._global_client = None
        GenAIModelSetup._global_agent_client = None
        created = []

        def fake_client(**kwargs):
            obj = SimpleNamespace(**kwargs)
            created.append(obj)
            return obj

        with patch(
            "src.common.schema.genai_model_setup.Client",
            side_effect=fake_client,
        ):
            tok = is_agent_request.set(False)
            try:
                fe_client = GenAIModelSetup.get_global_client()
            finally:
                is_agent_request.reset(tok)

            tok = is_agent_request.set(True)
            try:
                ag_client = GenAIModelSetup.get_global_client()
            finally:
                is_agent_request.reset(tok)

        assert fe_client is not ag_client
        assert fe_client.location == "global"
        assert ag_client.location == "global"
        assert (
            "creative-studio/izumi/"
            not in fe_client.http_options["headers"]["user-agent"]
        )
        assert (
            "creative-studio/izumi/"
            in ag_client.http_options["headers"]["user-agent"]
        )
    finally:
        GenAIModelSetup._global_client = orig_global
        GenAIModelSetup._global_agent_client = orig_global_agent


def test_frontend_model_config_includes_nano_banana_2_1_at_2k():
    repo_root = Path(__file__).resolve().parents[3]
    ts_source = (
        repo_root
        / "frontend"
        / "src"
        / "app"
        / "common"
        / "config"
        / "model-config.ts"
    ).read_text(encoding="utf-8")

    match = re.search(
        r"value:\s*'gemini-nano-banana-2\.1'(.*?)supportsVideoReference:\s*true",
        ts_source,
        re.DOTALL,
    )
    assert (
        match is not None
    ), "gemini-nano-banana-2.1 missing from model-config.ts"
    block = match.group(1)
    assert "viewValue: 'Nano Banana 2.1'" in block
    assert "maxReferenceImages: 14" in block
    assert "supportedResolutions: ['1K', '2K', '4K']" in block
    assert "defaultResolution: '2K'" in block
    assert "supportsGoogleSearch: true" in block


def test_image_rewriter_templates_favor_grounded_editorial_photography():
    assert "Generate a single, random" not in REWRITE_IMAGE_TEXT_PROMPT_TEMPLATE
    assert "'{}'" in REWRITE_IMAGE_TEXT_PROMPT_TEMPLATE
    assert "'{}'" in REWRITE_IMAGE_JSON_PROMPT_TEMPLATE
    assert (
        '"target_model": "Imagen 3"' not in REWRITE_IMAGE_JSON_PROMPT_TEMPLATE
    )
    assert (
        '"target_model": "gemini-nano-banana-2.1"'
        in REWRITE_IMAGE_JSON_PROMPT_TEMPLATE
    )
    assert "volumetric sunbeams" in RANDOM_IMAGE_PROMPT_TEMPLATE
    assert "do NOT use" in RANDOM_IMAGE_PROMPT_TEMPLATE
