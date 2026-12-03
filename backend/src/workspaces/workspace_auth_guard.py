# Copyright 2025 Google LLC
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


from fastapi import Depends, HTTPException, status

from src.users.user_model import UserModel, UserRoleEnum
from src.workspaces.repository.workspace_repository import WorkspaceRepository
from src.workspaces.schema.workspace_model import (
    WorkspaceModel,
    WorkspaceRoleEnum,
    WorkspaceScopeEnum,
)

WRITE_WORKSPACE_ROLES: frozenset[WorkspaceRoleEnum] = frozenset(
    {
        WorkspaceRoleEnum.EDITOR,
        WorkspaceRoleEnum.ADMIN,
        WorkspaceRoleEnum.OWNER,
    }
)


class WorkspaceAuth:
    """A dependency class that centralizes workspace authorization logic."""

    def __init__(self, workspace_repo: WorkspaceRepository = Depends()):
        self.workspace_repo = workspace_repo

    async def authorize(
        self,
        workspace_id: int,
        user: UserModel,
        *,
        require_write: bool = False,
        required_roles: (
            set[WorkspaceRoleEnum] | frozenset[WorkspaceRoleEnum] | None
        ) = None,
    ) -> WorkspaceModel:
        """The core authorization logic. Checks if a user has rights to a workspace.

        When ``require_write`` is True (or ``required_roles`` is provided), enforces
        role-based write authorization so read-only ``VIEWER`` members cannot mutate
        workspace resources.

        Raises HTTPException if unauthorized.
        Returns the WorkspaceModel if authorized.
        """
        # Check scope first (efficient query)
        scope = await self.workspace_repo.get_scope(workspace_id)

        if scope is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace with ID '{workspace_id}' not found.",
            )

        # Authorization checks
        is_admin = UserRoleEnum.ADMIN in user.roles
        is_public = scope == WorkspaceScopeEnum.PUBLIC

        if is_admin:
            return await self.workspace_repo.get_by_id(workspace_id)

        if require_write or required_roles is not None:
            allowed_roles = (
                required_roles
                if required_roles is not None
                else WRITE_WORKSPACE_ROLES
            )
            workspace = await self.workspace_repo.get_by_id(workspace_id)
            if (
                workspace is not None
                and getattr(workspace, "owner_id", None) == user.id
            ):
                return workspace

            member_role = await self.workspace_repo.get_member_role(
                workspace_id, user.id
            )
            if member_role is None or member_role not in allowed_roles:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have write permission in this workspace.",
                )
            return workspace

        if not is_public:
            is_member = await self.workspace_repo.is_member(
                workspace_id, user.id
            )
            if not is_member:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have permission to access this workspace.",
                )

        # If authorized, return the full workspace object
        return await self.workspace_repo.get_by_id(workspace_id)


# Global instance removed. Use Depends(WorkspaceAuth) instead.
# workspace_auth_service = WorkspaceAuth()
# AuthorizedWorkspace = Annotated[WorkspaceModel, Depends(workspace_auth_service.authorize)]
