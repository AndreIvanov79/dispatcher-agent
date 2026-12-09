"""OAuth for a Google user account (Gmail): a one-time consent, then refresh tokens.

    uv run dispatch-spike mail auth --client-secret ~/keys/client_secret.json

opens the browser consent screen and writes three lines to .env:

    GMAIL_CLIENT_ID=...         the OAuth client (Google Cloud Console → Desktop app)
    GMAIL_CLIENT_SECRET=...
    GMAIL_REFRESH_TOKEN=...     the mailbox owner's consent

Nothing else is stored: the hour-long access token is refreshed over httpx and kept
in memory, so the worker needs neither google-auth nor a browser, and every
credential of a deployment lives in its .env.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from dispatch.infra.env_file import env_path, reload_env, update_env_file
from dispatch.ports.base import AuthenticationError, ProviderUnavailableError

GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",  # read, label
    "https://www.googleapis.com/auth/gmail.send",
]
TOKEN_URI = "https://oauth2.googleapis.com/token"
CLIENT_ID_ENV = "GMAIL_CLIENT_ID"
CLIENT_SECRET_ENV = "GMAIL_CLIENT_SECRET"
REFRESH_TOKEN_ENV = "GMAIL_REFRESH_TOKEN"
ENV_NAMES = (CLIENT_ID_ENV, CLIENT_SECRET_ENV, REFRESH_TOKEN_ENV)


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", response.status_code))
    except ValueError:
        return str(response.status_code)


class GoogleUserToken:
    """Access token for one Google account, from the client and refresh token in .env."""

    def __init__(
        self,
        *,
        client_id_env: str = CLIENT_ID_ENV,
        client_secret_env: str = CLIENT_SECRET_ENV,
        refresh_token_env: str = REFRESH_TOKEN_ENV,
        env_file: str | Path | None = None,  # default: the .env the CLI loads
    ) -> None:
        self.names = (client_id_env, client_secret_env, refresh_token_env)
        self.env_file = Path(env_file) if env_file else None
        self._token: str | None = None
        self._expires = datetime.min.replace(tzinfo=UTC)
        self._refused = False  # Google refused the refresh token last time
        self._lock = asyncio.Lock()

    def _values(self) -> list[str]:
        return [os.environ.get(name, "").strip() for name in self.names]

    def _credentials(self) -> tuple[str, str, str]:
        values = self._values()
        if self._refused or not all(values):  # a re-auth may have rewritten .env
            reload_env(self.names, self.env_file)
            values = self._values()
        missing = [name for name, value in zip(self.names, values, strict=True) if not value]
        if missing:
            raise AuthenticationError(
                f"{', '.join(missing)} not set: run `dispatch-spike mail auth` (it writes .env)"
            )
        client_id, client_secret, refresh_token = values
        return client_id, client_secret, refresh_token

    async def access_token(self, client: httpx.AsyncClient, *, force: bool = False) -> str:
        async with self._lock:
            fresh = self._expires - datetime.now(UTC) > timedelta(seconds=60)
            if force or self._token is None or not fresh:
                self._token = await self._refresh(client)
            return self._token

    async def _refresh(self, client: httpx.AsyncClient) -> str:
        client_id, client_secret, refresh_token = self._credentials()
        try:
            response = await client.post(
                TOKEN_URI,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": client_id,
                    "client_secret": client_secret,
                },
            )
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(f"Google token refresh failed: {exc}") from exc
        if response.status_code in (400, 401):  # invalid_grant: revoked or expired consent
            self._token = None
            self._refused = True  # read .env again before the next try
            raise AuthenticationError(
                f"Google refused the refresh token ({_error_code(response)}): "
                "run `dispatch-spike mail auth` again"
            )
        if response.status_code >= 500 or response.status_code == 429:
            raise ProviderUnavailableError(f"Google token endpoint: HTTP {response.status_code}")
        response.raise_for_status()
        body = response.json()
        self._refused = False
        self._expires = datetime.now(UTC) + timedelta(seconds=int(body.get("expires_in", 3600)))
        rotated = body.get("refresh_token")
        if rotated and rotated != refresh_token:  # rare for Google, but keep the new one
            os.environ[self.names[2]] = rotated
            path = self.env_file or env_path()
            await asyncio.to_thread(update_env_file, path, {self.names[2]: rotated})
        return str(body["access_token"])


def authorize(
    client_secret_file: str | Path,
    scopes: list[str],
    *,
    env_file: Path,
    names: tuple[str, str, str] = ENV_NAMES,
) -> str:
    """Browser consent (the desktop OAuth client from Google Cloud Console). Writes the
    client and the refresh token to `env_file` and returns the account's email
    address; raises AuthenticationError when Gmail refuses the new token (e.g. the
    Gmail API is disabled in the client's project)."""
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise SystemExit("install the Gmail extra: uv sync --extra gmail") from exc
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_file), scopes=scopes)
    creds = flow.run_local_server(port=0, open_browser=True, prompt="consent")
    if not creds.refresh_token:
        raise AuthenticationError("Google returned no refresh token: run `mail auth` again")
    values = dict(zip(names, (creds.client_id, creds.client_secret, creds.refresh_token),
                      strict=True))  # fmt: skip
    update_env_file(env_file, values)
    os.environ.update(values)
    response = flow.authorized_session().get(
        "https://gmail.googleapis.com/gmail/v1/users/me/profile"
    )
    if not response.ok:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text[:300]
        raise AuthenticationError(
            f"the consent is saved to {env_file}, but Gmail refuses it "
            f"(HTTP {response.status_code}): {message}"
        )
    return str(response.json().get("emailAddress", "?"))
