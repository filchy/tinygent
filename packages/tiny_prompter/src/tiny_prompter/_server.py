from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
import logging
import threading
import time

from fastapi import FastAPI
from pydantic import ValidationError
from uvicorn import Config
from uvicorn import Server

from tiny_prompter._types import TinyPrompterCallbacks
from tiny_prompter._types import TinyPrompterCallbacksAdapter

logger = logging.getLogger(__name__)

Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

STOP_TIMEOUT = 10.0
STARTUP_TIMEOUT = 10.0


def _create_server(
    handler: Callable[[TinyPrompterCallbacks], None], lifespan: Lifespan | None = None
) -> FastAPI:
    app = FastAPI(lifespan=lifespan)

    @app.get('/health')
    def health():
        return {'i am': 'healthy'}

    @app.post('/callback')
    def callback(body: dict):
        try:
            msg = TinyPrompterCallbacksAdapter.validate_python(body)
        except ValidationError as e:
            logger.error(
                'could not validate body of the message: %s with error: %s',
                body,
                e,
            )
            return
        except Exception as e:
            logger.error(
                'unknown error while parsing callback body messaage: %s',
                e,
            )
            return

        try:
            handler(msg)
        except Exception as e:
            logger.error(
                'error occured while executing handler callback for message: %s | %e',
                msg,
                e,
            )
            return

        return True

    return app


class TinyPrompterClientServer(threading.Thread):
    def __init__(
        self,
        host: str,
        port: int,
        ssl_certfile: str | None,
        ssl_keyfile: str | None,
        callbacks: Callable[[TinyPrompterCallbacks], None],
    ) -> None:
        super().__init__(name='tiny-prompter-client-server', daemon=True)

        self._uvicorn_config = Config(
            app=_create_server(callbacks),
            host=host,
            port=port,
            ssl_certfile=ssl_certfile,
            ssl_keyfile=ssl_keyfile,
        )

        self._server = Server(self._uvicorn_config)

    @property
    def server(self) -> Server:
        return self._server

    @property
    def config(self) -> Config:
        return self._uvicorn_config

    @property
    def is_running(self) -> bool:
        return self.is_alive()

    def run(self) -> None:
        # uvicorn only installs signal handlers on the main thread, so running
        # the server from here is safe -- and it means SIGINT is no longer
        # delivered to the server directly, stop() has to ask it to exit.
        self._server.run()

    def wait_until_ready(self, timeout: float = STARTUP_TIMEOUT) -> bool:
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            if self._server.started:
                return True

            if not self.is_alive():
                return False

            time.sleep(0.05)

        return False

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        if not self.is_alive():
            return

        # flipping should_exit lets uvicorn drain the in-flight requests
        self._server.should_exit = True
        self.join(timeout)

        if self.is_alive():
            # the graceful drain overran its budget, drop what is still in flight
            self._server.force_exit = True
            self.join(timeout)

        if self.is_alive():
            # a thread cannot be killed the way a process can; it is a daemon
            # thread though, so it will not keep the interpreter alive
            logger.warning(
                'callback server did not shut down within %.1fs',
                2 * timeout,
            )
