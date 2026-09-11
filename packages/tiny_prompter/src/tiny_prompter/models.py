from __future__ import annotations

from datetime import datetime

from tinygent.core.types import TinyModel


class _Prompt(TinyModel):
    # db fields
    id: int
    id_prompt_folder: int
    path: str
    created_at: datetime
    updated_at: datetime

    # adds on
    tags: list[_Tag] = []
    versions: list[_PromptVersion] = []


class _Folder(TinyModel):
    # db fields
    id: int
    id_project: int
    id_parent_folder: int | None = None
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime

    # adds on
    tags: list[_Tag] = []
    environments: list[_Environment] = []


class _FullFolder(_Folder):
    # adds on
    prompts: list[_Prompt] = []
    folders: list[_Folder] = []


class _PromptVersion(TinyModel):
    # db fields
    id: int
    id_prompt: int
    content: str
    required_fields: list[str] | None = None
    optional_fields: list[str] | None = None
    description: str | None = None
    created_at: datetime

    # adds on
    environments: list[_Environment] = []


class _Environment(TinyModel):
    # db fields
    id: int
    id_project: int
    name: str
    color: str
    description: str | None = None
    created_at: datetime


class _Tag(TinyModel):
    # db fields
    id: int
    id_project: int
    label: str
    color: str
    description: str | None = None


class TinyPrompt(TinyModel):
    id_prompt: int
    id_version: int
    path: str
    content: str
    description: str | None = None
    tags: list[str] = []
    envs: list[str] = []
