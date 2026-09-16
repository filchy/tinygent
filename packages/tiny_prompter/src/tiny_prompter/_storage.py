from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Coroutine
import logging
import threading
import time
from typing import Any
from typing import TypeVar
from typing import overload

from tiny_prompter._http_client import TinyHttpPrompterClient
from tiny_prompter.models import TinyEnvironment
from tiny_prompter.models import TinyPrompt
from tiny_prompter.models import TinyTag
from tiny_prompter.models import _FullFolder
from tiny_prompter.models import _Prompt
from tiny_prompter.models import _PromptVersion
from tinygent.core.types import TinyModel

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=Any)
R = TypeVar('R', bound=TinyModel)


class _FolderQueryParams(TinyModel):
    pass


class _PromptQueryParams(TinyModel):
    # if prompt id is given -> searching for specific `prompt` + `prompt_version`
    # based on other attributes either by envs, id or just the newest one
    ids_prompt: list[int] | None = None

    # if prompt version id is given -> searching for specific
    # `prompt_version` + `prompt`
    ids_prompt_version: list[int] | None = None

    # if folder id is given -> searching for all specific `prompts`
    ids_folder: list[int] | None = None

    # if path is given -> searching for specific `prompt`
    paths: list[str] | None = None

    # if tags are given -> searching for specific `prompt`
    tags: list[str] | None = None

    # if envs are given -> searching for specific `prompt_version`
    envs: list[str] | None = None


class _TinyQueryRequest(TinyModel):
    folder_query_params: _FolderQueryParams | None = None
    prompt_query_params: _PromptQueryParams | None = None


class _TinyQueryResponse(TinyModel):
    folder_query_results: list[_FullFolder] | None = None
    prompt_query_results: list[_Prompt] | None = None


class _ExpirationCache:
    def __init__(self, ttl: float | None) -> None:
        self._ttl = ttl
        self._cache: dict[int, float] = {}

    def touch(self, id_: int) -> None:
        self._cache[id_] = time.monotonic()

    def discard(self, id_: int) -> None:
        if id_ not in self._cache:
            return

        self._cache.pop(id_)

    def is_expired(self, id_: int) -> bool:
        timestamp = self._cache.get(id_)

        if self._ttl is None:
            return False

        if timestamp is None:
            return True

        return time.monotonic() - timestamp >= self._ttl


class TinyLocalStorage:
    def __init__(self, ttl: float | None) -> None:
        self._prompts: dict[int, _Prompt] = {}
        self._cache = _ExpirationCache(ttl)

        # INFO: the callback server runs in a thread and mutates this cache, so
        # every read and write of _prompts has to go through the lock. Reentrant
        # because load_prompt/save_prompts delegate to their singular variants.
        self._lock = threading.RLock()

    # project
    def delete_project(self) -> None:
        with self._lock:
            for id_prompt in self._prompts:
                self._cache.discard(id_prompt)

            self._prompts = {}

    # folder
    def delete_folder(
        self,
        id_folder: int,
    ) -> None:
        logger.debug('Deleting prompt folder %d ...', id_folder)
        with self._lock:
            before = len(self._prompts)

            dropped = [
                k for k, v in self._prompts.items() if v.id_prompt_folder == id_folder
            ]
            for id_prompt in dropped:
                self._prompts.pop(id_prompt)
                self._cache.discard(id_prompt)

            deleted = before - len(self._prompts)

        logger.debug('Deleted %d prompts from folder %d', deleted, id_folder)

    # prompt
    def save_prompt(
        self,
        prompt: _Prompt,
    ) -> None:
        def _merge_by_key(old_items: list[R], new_items: list[R], key: str) -> list[R]:
            return list(
                {getattr(item, key): item for item in old_items + new_items}.values()
            )

        def _merge_prompt(old: _Prompt, new: _Prompt) -> _Prompt:
            if old.id != new.id:
                raise ValueError(
                    'cannot merge prompts with different ids, old id: %d new id: %d',
                    old.id,
                    new.id,
                )

            return new.model_copy(
                update={
                    # merging the versions carries their environments along
                    'versions': _merge_by_key(old.versions, new.versions, 'id'),
                    'tags': _merge_by_key(old.tags, new.tags, 'id'),
                }
            )

        with self._lock:
            if prompt.id in self._prompts:
                logger.debug(
                    '[LOCAL_STORAGE] prompt with id: %d already exists -> mergin new one into the old one',
                    prompt.id,
                )
                self._prompts[prompt.id] = _merge_prompt(
                    self._prompts[prompt.id], prompt
                )
            else:
                logger.debug(
                    '[LOCAL_STORAGE] saving new prompt with id: %d into local storage',
                    prompt.id,
                )
                self._prompts[prompt.id] = prompt

            # INFO: after the write, so a failed merge leaves no stamp behind
            self._cache.touch(prompt.id)

    def load_prompt(
        self,
        params: _PromptQueryParams,
    ) -> _Prompt | None:
        res_prompts = self.load_prompts(params)

        if res_prompts is None:
            logger.debug('Could not find any prompt matching params: %s', params)
            return None

        res_prompts = [p for p in res_prompts if not self._cache.is_expired(p.id)]
        if len(res_prompts) == 0:
            logger.debug('All prompts are expired')
            return None

        if len(res_prompts) > 1:
            logger.debug(
                'Find multiple prompts (%d) matching params: %s, retrieving only first one',
                len(res_prompts),
                params,
            )

        return res_prompts[0]

    def load_prompts(
        self,
        params: _PromptQueryParams,
    ) -> list[_Prompt] | None:
        id_prompt: int | None = None
        id_prompt_version: int | None = None

        if params.ids_prompt is not None and len(params.ids_prompt) > 0:
            id_prompt = params.ids_prompt[0]
            logger.warning(
                'Multiple prompt ids were given, selecting only first one: %d',
                params.ids_prompt[0],
            )

        if params.ids_prompt_version is not None and len(params.ids_prompt_version) > 0:
            id_prompt_version = params.ids_prompt_version[0]
            logger.warning(
                'Multiple prompt version ids were given, selecting only first one: %d',
                params.ids_prompt_version[0],
            )

        res_prompts: list[_Prompt]
        with self._lock:
            if id_prompt:
                found = self._prompts.get(id_prompt)
                res_prompts = [found] if found is not None else []
            else:
                res_prompts = list(self._prompts.values())

        if id_prompt_version:
            res_prompts = list(
                filter(
                    lambda x: id_prompt_version in [ver.id for ver in x.versions],
                    res_prompts,
                )
            )

        if params.ids_folder is not None and len(params.ids_folder) > 0:
            ids_folder = params.ids_folder
            res_prompts = list(
                filter(lambda x: x.id_prompt_folder in ids_folder, res_prompts)
            )

        if params.paths is not None and len(params.paths) > 0:
            paths = params.paths
            res_prompts = list(filter(lambda x: x.path in paths, res_prompts))

        if params.tags is not None and len(params.tags) > 0:
            tags = set(params.tags)
            res_prompts = list(
                filter(lambda x: tags <= {t.label for t in x.tags}, res_prompts)
            )

        if params.envs is not None and len(params.envs) > 0:
            envs = params.envs
            # INFO: environments live on the versions, so a prompt matches when any of
            # its versions is published to one of the requested envs
            res_prompts = list(
                filter(
                    lambda x: any(
                        env.name in envs
                        for ver in x.versions
                        for env in ver.environments
                    ),
                    res_prompts,
                )
            )

        if len(res_prompts) == 0:
            logger.debug('Could not find any prompt matching params: %s', params)
            return None

        return res_prompts

    def save_prompts(
        self,
        prompts: list[_Prompt],
    ) -> None:
        with self._lock:
            for prompt in prompts:
                self.save_prompt(prompt)

    def delete_prompt(
        self,
        id_prompt: int,
    ) -> None:
        logger.debug('Deleting prompt %d ...', id_prompt)
        with self._lock:
            if id_prompt not in self._prompts:
                logger.debug('Prompt %d not found, could not delete', id_prompt)
                return

            self._prompts.pop(id_prompt)
            self._cache.discard(id_prompt)
            logger.debug('Deleted prompt %d', id_prompt)

    # prompt version
    def save_prompt_version(
        self,
        prompt_version: _PromptVersion,
    ) -> None:
        logger.debug('Saving new prompt version %d', prompt_version.id)
        with self._lock:
            if prompt_version.id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not save new prompt version',
                    prompt_version.id_prompt,
                )
                return

            if any(
                v.id == prompt_version.id
                for v in self._prompts[prompt_version.id_prompt].versions
            ):
                logger.debug(
                    'Prompt version already exists, old version will be overwritten'
                )
                self._prompts[prompt_version.id_prompt].versions = [
                    v
                    for v in self._prompts[prompt_version.id_prompt].versions
                    if v.id != prompt_version.id
                ]

            self._prompts[prompt_version.id_prompt].versions.append(prompt_version)

            logger.debug(
                'New prompt version %d saved into prompt %d',
                prompt_version.id,
                prompt_version.id_prompt,
            )

    def delete_prompt_version(
        self,
        id_prompt: int,
        id_prompt_version: int,
    ) -> None:
        logger.debug(
            'Deleting prompt version %d from prompt %d', id_prompt_version, id_prompt
        )
        with self._lock:
            if id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not delete desired prompt version %d',
                    id_prompt,
                    id_prompt_version,
                )
                return

            prompt_version_exists = any(
                v.id == id_prompt_version for v in self._prompts[id_prompt].versions
            )
            if not prompt_version_exists:
                logger.debug(
                    'Prompt version %d not found in prompt: %d, could not delete desired prompt version',
                    id_prompt_version,
                    id_prompt,
                )
                return

            self._prompts[id_prompt].versions = [
                v for v in self._prompts[id_prompt].versions if v.id != id_prompt_version
            ]
            logger.debug(
                'Prompt version %d was successfully deleted from prompt %d',
                id_prompt_version,
                id_prompt,
            )

    # envs
    def delete_env(self, del_env: TinyEnvironment) -> None:
        count = 0

        logger.debug('Deleting env (%s) from all prompt versions', del_env)
        with self._lock:
            for p in self._prompts.values():
                for p_v in p.versions:
                    before = len(p_v.environments)
                    p_v.environments = list(
                        filter(lambda x: x.id != del_env.id, p_v.environments)
                    )
                    count += before - len(p_v.environments)

            logger.debug('Deleted %d occurances of %s env', count, del_env)

    def assign_env(
        self, prompt_version: _PromptVersion, assign_env: TinyEnvironment
    ) -> None:
        logger.debug(
            'Assigning env (%s) to version %d', assign_env.name, prompt_version.id
        )

        with self._lock:
            if prompt_version.id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not assign new env (%s) to prompt version %d',
                    prompt_version.id_prompt,
                    assign_env.name,
                    prompt_version.id,
                )
                return

            prompt = self._prompts[prompt_version.id_prompt]

            # removing env if previously assigned to different prompt version for current prompt
            for p_v in prompt.versions:
                p_v.environments = [e for e in p_v.environments if e.id != assign_env.id]

            # INFO: the callback carries the bare prompt version row, so its
            # environments are always empty -> the env is added to the cached version
            # instead, which keeps the other envs already assigned to it
            cached = next(
                (v for v in prompt.versions if v.id == prompt_version.id), None
            )
            if cached is None:
                prompt.versions.append(
                    prompt_version.model_copy(update={'environments': [assign_env]})
                )
            else:
                cached.environments.append(assign_env)

            logger.debug(
                'Prompt env (%s) assigned to prompt %d for prompt version %d',
                assign_env.name,
                prompt_version.id_prompt,
                prompt_version.id,
            )

    def unassign_env(
        self, prompt_version: _PromptVersion, unassign_env: TinyEnvironment
    ) -> None:
        logger.debug(
            'Unassigning env (%s) from version %d',
            unassign_env.name,
            prompt_version.id,
        )

        with self._lock:
            if prompt_version.id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not unassign env (%s) from prompt version %d',
                    prompt_version.id_prompt,
                    unassign_env.name,
                    prompt_version.id,
                )
                return

            cached = next(
                (
                    v
                    for v in self._prompts[prompt_version.id_prompt].versions
                    if v.id == prompt_version.id
                ),
                None,
            )
            if cached is None:
                logger.debug(
                    'Prompt version %d not cached, nothing to unassign env (%s) from',
                    prompt_version.id,
                    unassign_env.name,
                )
                return

            # INFO: the callback carries the bare prompt version row, so the env is
            # dropped from the cached version instead, which keeps the other envs
            cached.environments = [
                e for e in cached.environments if e.id != unassign_env.id
            ]

            logger.debug(
                'Prompt env (%s) unassigned from prompt %d for prompt version %d',
                unassign_env.name,
                prompt_version.id_prompt,
                prompt_version.id,
            )

    def update_env(self, updated_env: TinyEnvironment) -> None:
        count = 0

        logger.debug('Updating env (%s)', updated_env.id)
        with self._lock:
            for p in self._prompts.values():
                for pv in p.versions:
                    if updated_env.id not in {e.id for e in pv.environments}:
                        continue

                    count += 1
                    pv.environments = [
                        updated_env if e.id == updated_env.id else e
                        for e in pv.environments
                    ]

            logger.debug('Updated env (%s) at %d occurances', updated_env.id, count)

    # tags
    def delete_tag(self, del_tag: TinyTag) -> None:
        count = 0

        logger.debug('Deleting tag (%s) from all prompts', del_tag)
        with self._lock:
            for p in self._prompts.values():
                before = len(p.tags)
                p.tags = list(filter(lambda x: x.id != del_tag.id, p.tags))
                count += before - len(p.tags)

            logger.debug('Deleted %d occurances of %s tag', count, del_tag)

    def update_tag(self, updated_tag: TinyTag) -> None:
        count = 0

        logger.debug('Updating tag (%s) in all the prompts', updated_tag)
        with self._lock:
            for p in self._prompts.values():
                if updated_tag.id in {t.id for t in p.tags}:
                    count += 1
                    p.tags = list(filter(lambda x: x.id != updated_tag.id, p.tags))
                    p.tags.append(updated_tag)
            logger.debug('Updated %d occurances of %s tag', count, updated_tag)

    def assign_tag(self, id_prompt: int, new_tag: TinyTag) -> None:
        logger.debug('Assigning tag (%s) to prompt %d', new_tag.label, id_prompt)

        with self._lock:
            if id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not assign new tag (%s) to it',
                    id_prompt,
                    new_tag.label,
                )
                return

            if new_tag.label in {t.label for t in self._prompts[id_prompt].tags}:
                logger.debug(
                    'Tag %s already assigned to prompt %d', new_tag.label, id_prompt
                )
                return

            self._prompts[id_prompt].tags.append(new_tag)

            logger.debug(
                'Tag %s assigned to prompt %d successfully',
                new_tag.label,
                id_prompt,
            )

    def unassign_tag(self, id_prompt: int, deleted_tag: TinyTag) -> None:
        logger.debug('Unassigning tag (%s) from prompt %d', deleted_tag.label, id_prompt)

        with self._lock:
            if id_prompt not in self._prompts:
                logger.debug(
                    'Prompt %d not found, could not unassign tag (%s) from it',
                    id_prompt,
                    deleted_tag.label,
                )
                return

            if deleted_tag.label not in {t.label for t in self._prompts[id_prompt].tags}:
                logger.debug(
                    'Tag %s is not assigned to prompt %d', deleted_tag.label, id_prompt
                )
                return

            self._prompts[id_prompt].tags = list(
                filter(
                    lambda x: x.label != deleted_tag.label, self._prompts[id_prompt].tags
                )
            )

            logger.debug(
                'Tag %s unassigned from prompt %d successfully',
                deleted_tag.label,
                id_prompt,
            )


class TinyPrompterStorage:
    def __init__(
        self,
        project_id: int,
        http_client: TinyHttpPrompterClient,
        *,
        ttl: int | None = None,
    ) -> None:
        self._project_id = project_id
        self._http_client = http_client

        self._local_storage = TinyLocalStorage(ttl)
        self._prompts: list[_Prompt] = []

    @property
    def local_storage(self) -> TinyLocalStorage:
        return self._local_storage

    @staticmethod
    def _pick_version(
        prompt: _Prompt, params: _PromptQueryParams
    ) -> _PromptVersion | None:
        if params.ids_prompt_version:
            candidates = [
                x for x in prompt.versions if x.id in params.ids_prompt_version
            ]
        elif params.envs:
            candidates = [
                x
                for x in prompt.versions
                if any(env.name in params.envs for env in x.environments)  # pyright: ignore[reportOperatorIssue]
            ]
        else:
            candidates = prompt.versions

        if len(candidates) == 0:
            return None

        return max(candidates, key=lambda x: x.created_at)

    @classmethod
    def _prompt_to_tiny_prompt(
        cls, prompt: _Prompt, params: _PromptQueryParams
    ) -> TinyPrompt | None:
        prompt_version = cls._pick_version(prompt, params)

        if prompt_version is None:
            logger.debug(
                'Prompt with id: %d holds no version matching params: %s',
                prompt.id,
                params,
            )
            return None

        # tags hang off the prompt, environments off the picked version
        return TinyPrompt(
            id_prompt=prompt.id,
            id_version=prompt_version.id,
            path=prompt.path,
            content=prompt_version.content,
            description=prompt_version.description,
            tags=prompt.tags,
            envs=[env for env in prompt_version.environments],
        )

    def _run_sync(
        self,
        func: Callable[..., Coroutine[Any, Any, T]],
        **kwargs: Any,
    ) -> T:
        return asyncio.run(func(**kwargs))

    async def _query(self, req: _TinyQueryRequest) -> _TinyQueryResponse:
        try:
            response = await self._http_client.apost(
                f'/api/v1/project/{self._project_id}/query/',
                json=req.model_dump(),
            )

            if response.status_code != 200:
                logger.warning('Error occured while getting desired prompt')
                response.raise_for_status()

            res = _TinyQueryResponse.model_validate_json(response.content)
            return res

        except Exception as e:
            raise e

    @overload
    async def aget_prompt(
        self,
        *,
        prompt_id: int,
        prompt_path: None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None: ...

    @overload
    async def aget_prompt(
        self,
        *,
        prompt_id: None = None,
        prompt_path: str,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None: ...

    async def aget_prompt(
        self,
        *,
        prompt_id: int | None = None,
        prompt_version_id: int | None = None,
        prompt_path: str | None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None:
        params = _PromptQueryParams(
            ids_prompt=[prompt_id] if prompt_id is not None else None,
            ids_prompt_version=[prompt_version_id]
            if prompt_version_id is not None
            else None,
            paths=[prompt_path] if prompt_path is not None else None,
            tags=tags,
            envs=envs,
        )

        if (local_prompt := self._local_storage.load_prompt(params)) is not None:
            return self._prompt_to_tiny_prompt(local_prompt, params)

        try:
            response = await self._query(
                _TinyQueryRequest(
                    prompt_query_params=params,
                )
            )

            if (
                response.prompt_query_results is not None
                and len(response.prompt_query_results) > 0
            ):
                self._local_storage.save_prompts(response.prompt_query_results)
                return self._prompt_to_tiny_prompt(
                    response.prompt_query_results[0], params
                )

            return None

        except Exception as e:
            logger.error('Could not get desired prompt: %s', e)
            return None

    @overload
    async def aget_prompts(
        self,
        *,
        prompt_id: int,
        prompt_path: None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> list[TinyPrompt]: ...

    @overload
    async def aget_prompts(
        self,
        *,
        prompt_id: None = None,
        prompt_path: str,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> list[TinyPrompt]: ...

    async def aget_prompts(
        self,
        *,
        prompt_id: int | None = None,
        prompt_version_id: int | None = None,
        prompt_path: str | None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> list[TinyPrompt]:
        params = _PromptQueryParams(
            ids_prompt=[prompt_id] if prompt_id is not None else None,
            ids_prompt_version=[prompt_version_id]
            if prompt_version_id is not None
            else None,
            paths=[prompt_path] if prompt_path is not None else None,
            tags=tags,
            envs=envs,
        )

        try:
            response = await self._query(
                _TinyQueryRequest(
                    prompt_query_params=params,
                )
            )

            if (
                response.prompt_query_results is not None
                and len(response.prompt_query_results) > 0
            ):
                logger.debug(
                    'Retrieved %d prompts from query', len(response.prompt_query_results)
                )

                self._local_storage.save_prompts(response.prompt_query_results)

                loc_prompts = self._local_storage.load_prompts(params)
                if loc_prompts is None:
                    return []

                # INFO: the read back merges cached versions/tags in, but also
                # matches stale prompts -> server decides which ones exist
                returned_ids = {p.id for p in response.prompt_query_results}
                loc_prompts = [p for p in loc_prompts if p.id in returned_ids]

                tiny_prompts = [
                    self._prompt_to_tiny_prompt(p, params) for p in loc_prompts
                ]
                return [x for x in tiny_prompts if x is not None]

            logger.debug('No query results were retrieved.')
            return []

        except Exception as e:
            logger.error('Could not get desired prompt: %s', e)
            return []

    @overload
    def get_prompt(
        self,
        *,
        prompt_id: int,
        prompt_path: None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None: ...

    @overload
    def get_prompt(
        self,
        *,
        prompt_id: None = None,
        prompt_path: str,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None: ...

    def get_prompt(
        self,
        *,
        prompt_id: int | None = None,
        prompt_path: str | None = None,
        tags: list[str] | None = None,
        envs: list[str] | None = None,
    ) -> TinyPrompt | None:
        return self._run_sync(
            self.aget_prompt,
            prompt_id=prompt_id,
            prompt_path=prompt_path,
            tags=tags,
            envs=envs,
        )
