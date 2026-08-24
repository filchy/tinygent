import logging
from typing import get_args

from tiny_prompter._base import BasePrompterClient
from tiny_prompter._types import EventTypes
from tiny_prompter._types import TinyQueryManagerParams

logger = logging.getLogger(__name__)


class TinyPrompterClient(BasePrompterClient):
    def __init__(
        self,
        project_id: int,
        api_url: str,
        api_public_key: str,
        api_private_key: str,
        *,
        host: str | None = None,
        port: int | None = None,
        auto_update: bool = True,
        data_expiration_minutes: int | None = 30,
    ) -> None:
        super().__init__(
            project_id,
            api_url,
            api_private_key,
            api_public_key,
            host=host,
            port=port,
            auto_update=auto_update,
            data_expiration_minutes=data_expiration_minutes,
        )

    def subscribe(self, event_type: EventTypes | None = None) -> None:
        try:
            response = self.http_client.post(
                '/api/v1/webhooks/subscribe',
                json={
                    'callback_url': f'{self.local_server_url}/callback',
                    **({'event_type': event_type} if event_type is not None else {}),
                },
            )
            if response.status_code == 200:
                logger.info('subscribed to tinyprompter server(event=%s)', event_type)
            else:
                logger.error('Could not connect to tinyprompter server.')

        except Exception as e:
            logger.error('while connecting to tinyprompter server error occured: %s', e)

    def unsubscribe(self, event_type: EventTypes | None = None) -> None:
        try:
            response = self.http_client.post(
                '/api/v1/webhooks/unsubscribe',
                json={**({'event_type': event_type} if event_type else {})},
            )
            if response.status_code == 200:
                logger.info('Disconnected from tinyprompter server succesfully.')
            else:
                logger.warning('Could not disconnect from tinyprompter server')

        except Exception as e:
            logger.error(
                'while disconnecting from tinyprompter server error occured: %s', e
            )

    def start(self) -> None:
        if self.client_server.is_running:
            logger.warning('local server is already running')
            return

        self.client_server.start()

        for event_type in EventTypes.__constraints__:
            self.subscribe(get_args(event_type)[0])

    def stop(self) -> None:
        self.unsubscribe()
        self.client_server.stop()

    def query(self, params: TinyQueryManagerParams) -> None:
        pass
