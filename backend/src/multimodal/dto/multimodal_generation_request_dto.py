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

from typing import Annotated, Any
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from src.common.base_dto import BaseDto, GenerationModelEnum


ALLOWED_GENERATE_CONTENT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_output_tokens",
        "candidate_count",
        "stop_sequences",
        "response_mime_type",
        "response_schema",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "system_instruction",
        "thinking_config",
    }
)


class MultimodalConfigDto(BaseModel):
    """Allowlisted Gemini generation config parameters (excludes http_options, tools, safety_settings)."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: float | None = Field(default=None, ge=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=65536)
    candidate_count: int | None = Field(default=None, ge=1, le=8)
    stop_sequences: list[str] | None = None
    response_mime_type: str | None = None
    response_schema: dict[str, Any] | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    system_instruction: str | list[str] | None = None
    thinking_config: dict[str, Any] | None = None


class MultimodalGenerationRequestDto(BaseDto):
    workspace_id: Annotated[
        int,
        Field(description="The workspace ID this request belongs to."),
    ]
    prompt: Annotated[
        str,
        Field(description="The text prompt to send to the model."),
    ]
    media_items: Annotated[
        list[int] | None,
        Field(
            default=None,
            validation_alias=AliasChoices(
                "media_items", "mediaItems", "media_item_ids", "mediaItemIds"
            ),
            description="Optional list of MediaItem IDs to include.",
        ),
    ]
    assets: Annotated[
        list[int] | None,
        Field(
            default=None,
            validation_alias=AliasChoices(
                "assets", "source_asset_ids", "sourceAssetIds"
            ),
            description="Optional list of SourceAsset IDs to include.",
        ),
    ]
    model: Annotated[
        GenerationModelEnum,
        Field(
            default=GenerationModelEnum.GEMINI_3_5_FLASH,
            description="The Gemini model to use.",
        ),
    ]
    config: Annotated[
        MultimodalConfigDto | None,
        Field(
            default=None,
            description="Optional allowlisted configuration parameters for the model.",
        ),
    ]

    @property
    def media_item_ids(self) -> list[int] | None:
        return self.media_items

    @property
    def source_asset_ids(self) -> list[int] | None:
        return self.assets


class MultimodalGenerationResponseDto(BaseDto):
    text: str
