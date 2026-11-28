"""Small HTTP transport with no redirects, retries, or secret-bearing errors."""

import http.client
import json
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ServiceError(Exception):
    def __init__(self, label, status=None, *, rejected=False):
        super().__init__(label)
        self.label = label
        self.status = status
        self.rejected = rejected


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect())


def _read(response, limit):
    body = response.read(limit + 1)
    if len(body) > limit:
        raise ServiceError("ответ превысил лимит")
    return body


def request(url, *, payload=None, headers=None, max_bytes=262_144, timeout=15,
            telegram=False):
    request_headers = {"User-Agent": "GameNewsBot/1.0 (RSS reader)",
                       "Accept-Encoding": "identity", **(headers or {})}
    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        request_headers["Content-Type"] = "application/json"
    req = Request(url, data=body, headers=request_headers)
    try:
        with OPENER.open(req, timeout=timeout) as response:
            return _read(response, max_bytes)
    except HTTPError as exc:
        with exc:
            rejected = False
            if telegram and exc.code in {400, 401, 403, 404, 429}:
                try:
                    error = json.loads(_read(exc, max_bytes))
                    rejected = (isinstance(error, dict) and error.get("ok") is False
                                and error.get("error_code") == exc.code)
                except (ValueError, OSError, ServiceError, http.client.HTTPException):
                    pass
            raise ServiceError(f"HTTP {exc.code}", exc.code, rejected=rejected) from None
    except (URLError, OSError, http.client.HTTPException):
        raise ServiceError("сетевая ошибка или тайм-аут") from None


def request_json(url, **kwargs):
    try:
        data = json.loads(request(url, **kwargs))
    except ValueError:
        raise ServiceError("некорректный JSON") from None
    if not isinstance(data, dict):
        raise ServiceError("неожиданный ответ API")
    return data
