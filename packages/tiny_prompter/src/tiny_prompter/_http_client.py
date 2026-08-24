import httpx


class TinyHttpPrompterClient:
    def __init__(self, url: str, auth: httpx.BasicAuth) -> None:
        self._url = url
        self._auth = auth

    @property
    def url(self) -> str:
        return self._url

    def _url_endpoint(self, endpoint: str) -> str:
        return f'{self.url.rstrip("/")}/{endpoint.lstrip("/")}'

    def post(
        self,
        endpoint: str,
        *,
        json: dict | None = None,
        headers: dict | None = None,
        **kwargs,
    ) -> httpx.Response:
        with httpx.Client(**kwargs) as cli:
            response = cli.post(
                self._url_endpoint(endpoint),
                json=json,
                headers=headers,
                auth=self._auth,
            )
            return response

    async def apost(
        self,
        endpoint: str,
        *,
        json: dict | None = None,
        headers: dict | None = None,
        **kwargs,
    ) -> httpx.Response:
        async with httpx.AsyncClient(**kwargs) as cli:
            response = await cli.post(
                self._url_endpoint(endpoint),
                json=json,
                headers=headers,
                auth=self._auth,
            )
            return response

    def get(
        self,
        endpoint: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        **kwargs,
    ) -> httpx.Response:
        with httpx.Client(**kwargs) as cli:
            response = cli.get(
                self._url_endpoint(endpoint),
                params=params,
                headers=headers,
                auth=self._auth,
            )
            return response

    async def aget(
        self,
        endpoint: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        **kwargs,
    ) -> httpx.Response:
        async with httpx.AsyncClient(**kwargs) as cli:
            response = await cli.get(
                self._url_endpoint(endpoint),
                params=params,
                headers=headers,
                auth=self._auth,
            )
            return response
