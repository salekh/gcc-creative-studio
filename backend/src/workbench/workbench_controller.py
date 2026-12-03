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
"""API endpoints for workbench."""

import logging
import shutil

from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from src.auth.auth_guard import get_current_user
from src.common.request_context import is_agent_request
from src.projects.project_repository import StoryboardRepository
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.dto.workbench_dto import (
    TimelineRequest,
    TimelineCreate,
    TimelineUpdate,
    TimelineResponse,
    RenderTimelineRequest,
)
from src.galleries.dto.gallery_response_dto import MediaItemResponse
from src.workbench.workbench_service import WorkbenchService
from src.workspaces.workspace_auth_guard import WorkspaceAuth

router = APIRouter(
    prefix="/api/workbench",
    tags=["workbench"],
)

logger = logging.getLogger(__name__)
security = HTTPBearer()


def _parse_workspace_id(raw_ws: object) -> int:
    if isinstance(raw_ws, int) and not isinstance(raw_ws, bool):
        return raw_ws
    if isinstance(raw_ws, str) and raw_ws.isdigit():
        return int(raw_ws)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="workspace_id must be a valid integer.",
    )


async def _authorize_storyboard(
    storyboard_id: int | None,
    current_user: UserModel,
    storyboard_repo: StoryboardRepository,
) -> tuple[int, int] | None:
    if storyboard_id is None:
        return None
    ownership = await storyboard_repo.get_ownership_info(int(storyboard_id))
    if ownership is None:
        raise HTTPException(status_code=404, detail="Storyboard not found")
    owner_user_id, _ = ownership
    is_admin = UserRoleEnum.ADMIN in current_user.roles
    if not is_admin and owner_user_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail="Not authorized to access this storyboard timeline",
        )
    return ownership


async def _authorize_timeline(
    timeline_id: int,
    current_user: UserModel,
    service: WorkbenchService,
    storyboard_repo: StoryboardRepository,
    workspace_auth: WorkspaceAuth,
    *,
    require_write: bool = False,
) -> TimelineResponse:
    timeline = await service.get_timeline(timeline_id)
    if not timeline:
        raise HTTPException(status_code=404, detail="Timeline not found")
    sb_id = getattr(timeline, "storyboard_id", None)
    if sb_id is not None:
        ownership = await _authorize_storyboard(
            int(sb_id), current_user, storyboard_repo
        )
        if ownership is not None:
            await workspace_auth.authorize(
                workspace_id=ownership[1],
                user=current_user,
                require_write=require_write,
            )
    else:
        is_admin = UserRoleEnum.ADMIN in (current_user.roles or [])
        if not is_admin:
            tl_user = getattr(timeline, "user_id", None)
            if tl_user is None or str(tl_user) != str(current_user.id):
                raise HTTPException(
                    status_code=403,
                    detail="Not authorized to access this timeline",
                )
        raw_ws = getattr(timeline, "workspace_id", None)
        if isinstance(raw_ws, int) and not isinstance(raw_ws, bool):
            await workspace_auth.authorize(
                workspace_id=raw_ws,
                user=current_user,
                require_write=require_write,
            )
        elif isinstance(raw_ws, str) and raw_ws.isdigit():
            await workspace_auth.authorize(
                workspace_id=int(raw_ws),
                user=current_user,
                require_write=require_write,
            )
        elif not is_admin:
            raise HTTPException(
                status_code=403,
                detail="Timeline is missing a valid workspace_id",
            )
    return timeline


@router.post(
    "/timelines/{timeline_id}/render",
    response_model=MediaItemResponse,
)
async def render_timeline_by_id(
    timeline_id: int,
    request: Request,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    await _authorize_timeline(
        timeline_id,
        current_user,
        service,
        storyboard_repo,
        workspace_auth,
        require_write=True,
    )
    executor = request.app.state.executor
    result = await service.render_timeline_by_id(
        timeline_id, current_user, executor
    )
    if not result:
        raise HTTPException(status_code=404, detail="Timeline not found")
    return result


@router.post("/render", response_model=MediaItemResponse)
async def render_timeline(
    req: RenderTimelineRequest,
    request: Request,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    if not req.timeline_id:
        raise HTTPException(status_code=400, detail="timeline_id is required")
    await _authorize_timeline(
        req.timeline_id,
        current_user,
        service,
        storyboard_repo,
        workspace_auth,
        require_write=True,
    )
    executor = request.app.state.executor
    result = await service.render_timeline_by_id(
        req.timeline_id, current_user, executor
    )
    if not result:
        raise HTTPException(status_code=404, detail="Timeline not found")
    return result


@router.post(
    "/timelines",
    response_model=TimelineResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_timeline(
    timeline_create: TimelineCreate,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    ws_id = _parse_workspace_id(getattr(timeline_create, "workspace_id", None))
    await workspace_auth.authorize(
        workspace_id=ws_id, user=current_user, require_write=True
    )
    sb_id = getattr(timeline_create, "storyboard_id", None)
    ownership = await _authorize_storyboard(
        sb_id, current_user, storyboard_repo
    )
    if ownership is not None and ownership[1] != ws_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Timeline workspace_id does not match storyboard workspace.",
        )
    timeline_create.workspace_id = ws_id
    timeline_create.user_id = current_user.id
    # The agent re-creates the timeline on every stitch; replace the
    # storyboard's existing cut in place so the Workbench follows the live one.
    return await service.create_timeline(
        timeline_create, reuse_for_storyboard=is_agent_request.get()
    )


@router.get("/timelines/{timeline_id}", response_model=TimelineResponse)
async def get_timeline(
    timeline_id: int,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    return await _authorize_timeline(
        timeline_id, current_user, service, storyboard_repo, workspace_auth
    )


@router.get("/timelines", response_model=list[TimelineResponse])
async def list_timelines(
    storyboard_id: int,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
):
    ownership = await _authorize_storyboard(
        storyboard_id, current_user, storyboard_repo
    )
    if ownership is not None:
        await workspace_auth.authorize(
            workspace_id=ownership[1], user=current_user
        )
    return await service.list_timelines(storyboard_id)


@router.put("/timelines/{timeline_id}", response_model=TimelineResponse)
async def update_timeline(
    timeline_id: int,
    timeline_update: TimelineUpdate,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    existing = await _authorize_timeline(
        timeline_id,
        current_user,
        service,
        storyboard_repo,
        workspace_auth,
        require_write=True,
    )
    target_ws_raw = getattr(timeline_update, "workspace_id", None)
    if target_ws_raw is None:
        target_ws_raw = getattr(existing, "workspace_id", None)
    target_ws_id = _parse_workspace_id(target_ws_raw)
    await workspace_auth.authorize(
        workspace_id=target_ws_id, user=current_user, require_write=True
    )
    target_sb_id = getattr(timeline_update, "storyboard_id", None)
    effective_sb_id = (
        target_sb_id
        if target_sb_id is not None
        else getattr(existing, "storyboard_id", None)
    )
    ownership = await _authorize_storyboard(
        effective_sb_id, current_user, storyboard_repo
    )
    if ownership is not None and ownership[1] != target_ws_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Timeline workspace_id does not match target storyboard workspace.",
        )
    timeline_update.workspace_id = target_ws_id
    timeline_update.user_id = (
        getattr(existing, "user_id", None) or current_user.id
    )
    timeline = await service.update_timeline(timeline_id, timeline_update)
    if not timeline:
        raise HTTPException(status_code=404, detail="Timeline not found")
    return timeline


@router.delete(
    "/timelines/{timeline_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_timeline(
    timeline_id: int,
    current_user: UserModel = Depends(get_current_user),
    service: WorkbenchService = Depends(),
    storyboard_repo: StoryboardRepository = Depends(),
    workspace_auth: WorkspaceAuth = Depends(),
):
    await _authorize_timeline(
        timeline_id,
        current_user,
        service,
        storyboard_repo,
        workspace_auth,
        require_write=True,
    )
    success = await service.delete_timeline(timeline_id)
    if not success:
        raise HTTPException(status_code=404, detail="Timeline not found")
    return None
