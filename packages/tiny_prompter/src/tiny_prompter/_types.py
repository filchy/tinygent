from enum import StrEnum
from typing import Annotated
from typing import Any
from typing import Generic
from typing import Literal
from typing import TypeVar

from pydantic import Field
from pydantic import TypeAdapter

from tiny_prompter.models import TinyEnvironment
from tiny_prompter.models import TinyTag
from tiny_prompter.models import _PromptVersion
from tinygent.core.types import TinyModel


class FolderQueryParams(TinyModel):
    pass


class PromptQueryParams(TinyModel):
    prompt_ids: list[int] | None = None
    prompt_version_ids: list[int] | None = None
    folder_ids: list[int] | None = None
    paths: list[str] | None = None
    tags: list[str] | None = None
    envs: list[str] | None = None


class TinyQueryManagerParams(TinyModel):
    folder_params: FolderQueryParams | None = None
    prompt_params: PromptQueryParams | None = None


class TinyWebhookEventType(StrEnum):
    PROJECT_DELETED = 'project.deleted'
    PROMPT_DELETED = 'prompt.deleted'
    PROMPT_VERSION_CREATED = 'prompt.version.created'
    PROMPT_VERSION_DELETED = 'prompt.version.deleted'
    PROMPT_ENV_DELETED = 'prompt.env.deleted'
    PROMPT_ENV_UPDATED = 'prompt.env.updated'
    PROMPT_ENV_ASSIGN_CHANGED = 'prompt.env.assign-changed'
    PROMPT_TAG_DELETED = 'prompt.tag.deleted'
    PROMPT_TAG_UPDATED = 'prompt.tag.updated'
    PROMPT_TAG_ASSIGN_CHANGED = 'prompt.tag.assign-changed'
    FOLDER_DELETED = 'folder.deleted'


# project
ProjectDeletedEventType = Literal[TinyWebhookEventType.PROJECT_DELETED]
# prompt
PromptDeletedEventType = Literal[TinyWebhookEventType.PROMPT_DELETED]
# prompt version
PromptVersionCreatedEventType = Literal[TinyWebhookEventType.PROMPT_VERSION_CREATED]
PromptVersionDeletedEventType = Literal[TinyWebhookEventType.PROMPT_VERSION_DELETED]
# env
PromptEnvDeletedEventType = Literal[TinyWebhookEventType.PROMPT_ENV_DELETED]
PromptEnvUpdateEventType = Literal[TinyWebhookEventType.PROMPT_ENV_UPDATED]
PromptEnvAssignChangedEventType = Literal[TinyWebhookEventType.PROMPT_ENV_ASSIGN_CHANGED]
# tag
PromptTagDeletedEventType = Literal[TinyWebhookEventType.PROMPT_TAG_DELETED]
PromptTagUpdatedEventType = Literal[TinyWebhookEventType.PROMPT_TAG_UPDATED]
PromptTagAssignChangedEventType = Literal[TinyWebhookEventType.PROMPT_TAG_ASSIGN_CHANGED]
# folder
FolderDeletedEventType = Literal[TinyWebhookEventType.FOLDER_DELETED]


EventTypes = TypeVar(
    'EventTypes',
    # project
    ProjectDeletedEventType,
    # prompt
    PromptDeletedEventType,
    # prompt version
    PromptVersionCreatedEventType,
    PromptVersionDeletedEventType,
    # env
    PromptEnvDeletedEventType,
    PromptEnvUpdateEventType,
    PromptEnvAssignChangedEventType,
    # tag
    PromptTagDeletedEventType,
    PromptTagUpdatedEventType,
    PromptTagAssignChangedEventType,
    # folder
    FolderDeletedEventType,
)


class CallbackResponse(TinyModel, Generic[EventTypes]):
    type: EventTypes

    body: Any


# project.deleted
class ProjectDeletedBody(TinyModel):
    id_project: int


class ProjectDeletedCallback(CallbackResponse[ProjectDeletedEventType]):
    type: ProjectDeletedEventType = TinyWebhookEventType.PROJECT_DELETED

    body: ProjectDeletedBody


# prompt.deleted
class PromptDeletedBody(TinyModel):
    id_prompt: int


class PromptDeletedCallback(CallbackResponse[PromptDeletedEventType]):
    type: PromptDeletedEventType = TinyWebhookEventType.PROMPT_DELETED

    body: PromptDeletedBody


# prompt.version.created
class PromptVersionCreatedBody(TinyModel):
    new_prompt_version: _PromptVersion


class PromptVersionCreatedCallback(CallbackResponse[PromptVersionCreatedEventType]):
    type: PromptVersionCreatedEventType = TinyWebhookEventType.PROMPT_VERSION_CREATED

    body: PromptVersionCreatedBody


# prompt.version.deleted
class PromptVersionDeletedBody(TinyModel):
    id_prompt: int

    id_version: int


class PromptVersionDeletedCallback(CallbackResponse[PromptVersionDeletedEventType]):
    type: PromptVersionDeletedEventType = TinyWebhookEventType.PROMPT_VERSION_DELETED

    body: PromptVersionDeletedBody


# prompt.env.deleted
class PromptEnvDeletedBody(TinyModel):
    deleted_env: TinyEnvironment


class PromptEnvDeletedCallback(CallbackResponse[PromptEnvDeletedEventType]):
    type: PromptEnvDeletedEventType = TinyWebhookEventType.PROMPT_ENV_DELETED

    body: PromptEnvDeletedBody


# prompt.env.updated
class PromptEnvUpdateBody(TinyModel):
    updated_env: TinyEnvironment


class PromptEnvUpdateCallback(CallbackResponse[PromptEnvUpdateEventType]):
    type: PromptEnvUpdateEventType = TinyWebhookEventType.PROMPT_ENV_UPDATED

    body: PromptEnvUpdateBody


# prompt.env.assign-changed
class PromptEnvAssignChangedBody(TinyModel):
    prompt_version: _PromptVersion

    env: TinyEnvironment

    change_type: Literal['assign', 'unassign']


class PromptEnvAssignChangedCallback(CallbackResponse[PromptEnvAssignChangedEventType]):
    type: PromptEnvAssignChangedEventType = (
        TinyWebhookEventType.PROMPT_ENV_ASSIGN_CHANGED
    )

    body: PromptEnvAssignChangedBody


# prompt.tag.deleted
class PromptTagDeletedBody(TinyModel):
    deleted_tag: TinyTag


class PromptTagDeletedCallback(CallbackResponse[PromptTagDeletedEventType]):
    type: PromptTagDeletedEventType = TinyWebhookEventType.PROMPT_TAG_DELETED

    body: PromptTagDeletedBody


# prompt.tag.updated
class PromptTagUpdatedBody(TinyModel):
    updated_tag: TinyTag


class PromptTagUpdatedCallback(CallbackResponse[PromptTagUpdatedEventType]):
    type: PromptTagUpdatedEventType = TinyWebhookEventType.PROMPT_TAG_UPDATED

    body: PromptTagUpdatedBody


# prompt.tag.assign-changed
class PromptTagAssignChangedBody(TinyModel):
    id_prompt: int

    tag: TinyTag

    change_type: Literal['assign', 'unassign']


class PromptTagAssignChangedCallback(CallbackResponse[PromptTagAssignChangedEventType]):
    type: PromptTagAssignChangedEventType = (
        TinyWebhookEventType.PROMPT_TAG_ASSIGN_CHANGED
    )

    body: PromptTagAssignChangedBody


# folder.deleted
class FolderDeletedBody(TinyModel):
    id_folder: int


class FolderDeletedCallback(CallbackResponse[FolderDeletedEventType]):
    type: FolderDeletedEventType = TinyWebhookEventType.FOLDER_DELETED

    body: FolderDeletedBody


TinyPrompterCallbacks = Annotated[
    # project
    ProjectDeletedCallback
    # prompt
    | PromptDeletedCallback
    # prompt version
    | PromptVersionCreatedCallback
    | PromptVersionDeletedCallback
    # env
    | PromptEnvDeletedCallback
    | PromptEnvUpdateCallback
    | PromptEnvAssignChangedCallback
    # tag
    | PromptTagDeletedCallback
    | PromptTagUpdatedCallback
    | PromptTagAssignChangedCallback
    # folder
    | FolderDeletedCallback,
    Field(discriminator='type'),
]

TinyPrompterCallbacksAdapter: TypeAdapter[TinyPrompterCallbacks] = TypeAdapter(
    TinyPrompterCallbacks
)
