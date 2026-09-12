from abc import ABC
from abc import abstractmethod
from collections.abc import Awaitable
import logging

import httpx

from tiny_prompter._http_client import TinyHttpPrompterClient
from tiny_prompter._server import TinyPrompterClientServer
from tiny_prompter._storage import TinyPrompterStorage
from tiny_prompter._types import EventTypes
from tiny_prompter._types import FolderDeletedBody
from tiny_prompter._types import ProjectDeletedBody
from tiny_prompter._types import PromptDeletedBody
from tiny_prompter._types import PromptEnvAssignChangedBody
from tiny_prompter._types import PromptEnvDeletedBody
from tiny_prompter._types import PromptEnvUpdateBody
from tiny_prompter._types import PromptTagAssignChangedBody
from tiny_prompter._types import PromptTagDeletedBody
from tiny_prompter._types import PromptTagUpdatedBody
from tiny_prompter._types import PromptVersionCreatedBody
from tiny_prompter._types import PromptVersionDeletedBody
from tiny_prompter._types import TinyPrompterCallbacks
from tiny_prompter._types import TinyWebhookEventType

logger = logging.getLogger(__name__)


class BasePrompterClient(ABC):
    def __init__(
        self,
        project_id: int,
        api_url: str,
        api_private_key: str,
        api_public_key: str,
        *,
        host: str | None,
        port: int | None,
        ssl_certifile: str | None = None,
        ssl_keyfile: str | None = None,
        ttl: int | None = 30,
    ) -> None:
        # general
        self._project_id = project_id

        # api
        self.api_url = api_url
        self.api_public_key = api_public_key
        self._api_private_key = api_private_key

        # local server
        self._host = host if host is not None else '127.0.0.1'
        self._port = port if port is not None else 8000

        if (ssl_certifile is None) != (ssl_keyfile is None):
            raise

        self._ssl_certifile = ssl_certifile
        self._ssl_keyfile = ssl_keyfile

        self.__client_server: TinyPrompterClientServer | None = None

        # local vars
        self.__http_client: TinyHttpPrompterClient = TinyHttpPrompterClient(
            api_url,
            httpx.BasicAuth(
                username=self.api_public_key, password=self._api_private_key
            ),
        )
        self.__storage: TinyPrompterStorage = TinyPrompterStorage(
            project_id,
            self.__http_client,
            ttl=ttl,
        )

    @property
    def storage(self) -> TinyPrompterStorage:
        return self.__storage

    @property
    def http_client(self) -> TinyHttpPrompterClient:
        return self.__http_client

    @property
    def project_id(self) -> int:
        return self._project_id

    @property
    def client_server(self) -> TinyPrompterClientServer:
        if self.__client_server is None:
            self.__client_server = TinyPrompterClientServer(
                host=self._host,
                port=self._port,
                ssl_certfile=self._ssl_certifile,
                ssl_keyfile=self._ssl_keyfile,
                callbacks=self._callback_handler,
            )

        return self.__client_server

    @property
    def local_server_url(self) -> str:
        scheme = 'http' if self._ssl_certifile is None else 'https'
        return f'{scheme}://{self._host}:{self._port}'

    @abstractmethod
    def start(self) -> None | Awaitable[None]: ...

    @abstractmethod
    def stop(self) -> None | Awaitable[None]: ...

    @abstractmethod
    def subscribe(self, event_type: EventTypes) -> None | Awaitable[None]: ...

    @abstractmethod
    def unsubscribe(self, event_type: EventTypes | None) -> None | Awaitable[None]: ...

    def __enter__(self) -> 'BasePrompterClient':
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def wait(self) -> None:
        if not self.client_server.is_running:
            return

        try:
            self.client_server.join()
        except KeyboardInterrupt:
            # SIGINT only reaches the main thread now, so the server has to be
            # asked to shut down instead of being signalled directly
            self.client_server.stop()

    def _callback_handler(self, msg: TinyPrompterCallbacks) -> None:
        logger.debug('callback handler received msg: %s', msg)

        match msg.type:
            # project
            case TinyWebhookEventType.PROJECT_DELETED:
                self._on_project_deleted(msg.body)
            # prompt
            case TinyWebhookEventType.PROMPT_DELETED:
                self._on_prompt_deleted(msg.body)
            case TinyWebhookEventType.PROMPT_VERSION_CREATED:
                self._on_prompt_version_created(msg.body)
            # prompt version
            case TinyWebhookEventType.PROMPT_VERSION_DELETED:
                self._on_prompt_version_deleted(msg.body)
            # env
            case TinyWebhookEventType.PROMPT_ENV_DELETED:
                self._on_prompt_env_deleted(msg.body)
            case TinyWebhookEventType.PROMPT_ENV_UPDATED:
                self._on_prompt_env_update(msg.body)
            case TinyWebhookEventType.PROMPT_ENV_ASSIGN_CHANGED:
                self._on_prompt_env_assign_changed(msg.body)
            # tag
            case TinyWebhookEventType.PROMPT_TAG_DELETED:
                self._on_prompt_tag_deleted(msg.body)
            case TinyWebhookEventType.PROMPT_TAG_UPDATED:
                self._on_prompt_tag_update(msg.body)
            case TinyWebhookEventType.PROMPT_TAG_ASSIGN_CHANGED:
                self._on_prompt_tag_assign_changed(msg.body)
            # folder
            case TinyWebhookEventType.FOLDER_DELETED:
                self._on_folder_deleted(msg.body)
            case _:
                logger.warning('unhandled callback event type: %s', msg.type)

    def _on_project_deleted(self, body: ProjectDeletedBody) -> None:
        if body.id_project == self.project_id:
            self.storage.local_storage.delete_project()

    def _on_prompt_deleted(self, body: PromptDeletedBody) -> None:
        self.storage.local_storage.delete_prompt(body.id_prompt)

    def _on_prompt_version_created(self, body: PromptVersionCreatedBody) -> None:
        self.storage.local_storage.save_prompt_version(body.new_prompt_version)

    def _on_prompt_version_deleted(self, body: PromptVersionDeletedBody) -> None:
        self.storage.local_storage.delete_prompt_version(body.id_prompt, body.id_version)

    def _on_prompt_env_deleted(self, body: PromptEnvDeletedBody) -> None:
        self.storage.local_storage.delete_env(body.deleted_env)

    def _on_prompt_env_update(self, body: PromptEnvUpdateBody) -> None:
        self.storage.local_storage.update_env(body.updated_env)

    def _on_prompt_env_assign_changed(self, body: PromptEnvAssignChangedBody) -> None:
        match body.change_type:
            case 'assign':
                self.storage.local_storage.assign_env(body.prompt_version, body.env)
            case 'unassign':
                self.storage.local_storage.unassign_env(body.prompt_version, body.env)
            case _:
                logger.warning('Unknown env assign change type: %s', body.change_type)

    def _on_prompt_tag_deleted(self, body: PromptTagDeletedBody) -> None:
        self.storage.local_storage.delete_tag(body.deleted_tag)

    def _on_prompt_tag_update(self, body: PromptTagUpdatedBody) -> None:
        self.storage.local_storage.update_tag(body.updated_tag)

    def _on_prompt_tag_assign_changed(self, body: PromptTagAssignChangedBody) -> None:
        match body.change_type:
            case 'assign':
                self.storage.local_storage.assign_tag(body.id_prompt, body.tag)
            case 'unassign':
                self.storage.local_storage.unassign_tag(body.id_prompt, body.tag)
            case _:
                logger.warning('Unknown tag assign change type: %s', body.change_type)

    def _on_folder_deleted(self, body: FolderDeletedBody) -> None:
        self.storage.local_storage.delete_folder(body.id_folder)
