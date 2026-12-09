"""Telegram Bot API over httpx: messages, documents, inline buttons, updates.

    providers:
      messaging:
        - provider: telegram
          options:
            bot_token_env: TELEGRAM_BOT_TOKEN        # from @BotFather (.env)
            group_chat_id_env: TELEGRAM_GROUP_CHAT_ID  # optional dispatch group (.env)

Tokens and chat ids live in .env only; the YAML names the variables.

A small client instead of a bot framework: the worker needs a handful of methods,
long polling and full control over retries. The token is part of every request URL,
so httpx's request log is redacted.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
from typing import Any, ClassVar

import httpx

from dispatch.ports.base import (
    AuthenticationError,
    Capability,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.ports.messaging import Recipient, SentMessage
from dispatch.registry import register

log = logging.getLogger(__name__)

API = "https://api.telegram.org"
Button = tuple[str, str]  # (label, callback data up to 64 bytes)
_TOKEN_IN_URL = re.compile(r"/bot[^/\s]+/")


class _RedactToken(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            record.args = tuple(
                _TOKEN_IN_URL.sub("/bot***/", str(a)) if isinstance(a, (str, httpx.URL)) else a
                for a in (record.args if isinstance(record.args, tuple) else (record.args,))
            )
        record.msg = _TOKEN_IN_URL.sub("/bot***/", str(record.msg))
        return True


logging.getLogger("httpx").addFilter(_RedactToken())


def escape(text: object) -> str:
    """Text for parse_mode=HTML."""
    return html.escape(str(text), quote=False)


def keyboard(rows: list[list[Button]] | None) -> str | None:
    if rows is None:
        return None
    for row in rows:
        for _, data in row:
            if len(data.encode()) > 64:
                raise ValueError(f"callback data over 64 bytes: {data!r}")
    return json.dumps(
        {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row] for row in rows]}
    )


def who_wrote(updates: list[dict[str, Any]]) -> tuple[dict[int, str], dict[int, str]]:
    """People and group chats seen in updates: ({user_id: name}, {chat_id: title})."""
    people: dict[int, str] = {}
    groups: dict[int, str] = {}
    for update in updates:
        event = update.get("message") or update.get("callback_query") or {}
        user = event.get("from") or {}
        if user.get("id") and not user.get("is_bot"):
            name = " ".join(filter(None, [user.get("first_name"), user.get("last_name")]))
            if user.get("username"):
                name = f"{name} (@{user['username']})".strip()
            people[int(user["id"])] = name or "?"
        chat = event.get("chat") or (event.get("message") or {}).get("chat") or {}
        if chat.get("type") in ("group", "supergroup"):
            groups[int(chat["id"])] = str(chat.get("title") or "?")
    return people, groups


@register(Port.MESSAGING, "telegram")
class TelegramBot:
    provider: ClassVar[str] = "telegram"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.SEND_MESSAGE})

    def __init__(
        self,
        *,
        tenant_id: str,
        bot_token_env: str = "TELEGRAM_BOT_TOKEN",
        group_chat_id_env: str = "TELEGRAM_GROUP_CHAT_ID",
        api_base: str = API,
        timeout: float = 30.0,
        retry_delays: tuple[float, ...] = (1.0, 2.0, 4.0),
        transport: httpx.AsyncBaseTransport | None = None,  # tests
    ) -> None:
        self.tenant_id = tenant_id
        self.bot_token_env = bot_token_env
        self.group_chat_id = os.environ.get(group_chat_id_env, "").strip() or None
        self.api_base = api_base.rstrip("/")
        self.retry_delays = retry_delays
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport)

    # --- port ------------------------------------------------------------------------

    async def send(self, to: Recipient, text: str) -> SentMessage:
        message_id = await self.send_message(to.address, escape(text))
        return SentMessage(provider=self.provider, message_id=str(message_id))

    # --- Bot API ---------------------------------------------------------------------

    async def send_message(
        self, chat_id: int | str, text: str, *, buttons: list[list[Button]] | None = None
    ) -> int:
        """`text` is HTML (use `escape` for values)."""
        data = {"chat_id": str(chat_id), "text": text, "parse_mode": "HTML",
                "link_preview_options": json.dumps({"is_disabled": True})}  # fmt: skip
        if markup := keyboard(buttons):
            data["reply_markup"] = markup
        result = await self.call("sendMessage", data=data)
        return int(result["message_id"])

    async def send_document(
        self,
        chat_id: int | str,
        filename: str,
        content: bytes,
        *,
        caption: str | None = None,
        buttons: list[list[Button]] | None = None,
    ) -> int:
        data = {"chat_id": str(chat_id), "parse_mode": "HTML"}
        if caption:
            data["caption"] = caption[:1024]
        if markup := keyboard(buttons):
            data["reply_markup"] = markup
        result = await self.call("sendDocument", data=data, files={"document": (filename, content)})
        return int(result["message_id"])

    async def edit_text(
        self,
        chat_id: int | str,
        message_id: int | str,
        text: str,
        *,
        buttons: list[list[Button]] | None = None,
    ) -> None:
        data = {"chat_id": str(chat_id), "message_id": str(message_id), "text": text,
                "parse_mode": "HTML"}  # fmt: skip
        data["reply_markup"] = keyboard(buttons) or json.dumps({"inline_keyboard": []})
        await self.call("editMessageText", data=data)

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None:
        data = {"callback_query_id": callback_id}
        if text:
            data["text"] = text[:200]
        await self.call("answerCallbackQuery", data=data)

    async def get_updates(self, offset: int | None, *, wait: int = 25) -> list[dict[str, Any]]:
        """Long polling: returns as soon as there are updates, or after `wait` seconds."""
        params: dict[str, Any] = {
            "timeout": wait,
            "allowed_updates": json.dumps(["message", "callback_query"]),
        }
        if offset is not None:
            params["offset"] = offset
        result = await self.call("getUpdates", data=params, timeout=httpx.Timeout(wait + 15.0))
        return list(result)

    async def get_me(self) -> dict[str, Any]:
        result = await self.call("getMe")
        return dict(result)

    # --- transport -------------------------------------------------------------------

    def _url(self, method: str) -> str:
        token = os.environ.get(self.bot_token_env)
        if not token:
            raise AuthenticationError(
                f"environment variable {self.bot_token_env} is not set (Telegram bot token)"
            )
        return f"{self.api_base}/bot{token}/{method}"

    async def call(self, method: str, **kwargs: Any) -> Any:
        delays = iter(self.retry_delays)
        while True:
            try:
                response = await self.client.post(self._url(method), **kwargs)
            except httpx.TransportError as exc:
                delay = next(delays, None)
                if delay is None:
                    raise ProviderUnavailableError(f"Telegram {method}: {exc!r}") from exc
                await asyncio.sleep(delay)
                continue
            try:
                body = response.json()
            except ValueError:
                body = {"ok": False, "description": response.text[:200]}
            if body.get("ok"):
                return body["result"]
            status = response.status_code
            description = body.get("description", f"HTTP {status}")
            if status == 429 or status >= 500:
                retry_after = (body.get("parameters") or {}).get("retry_after")
                delay = next(delays, None)
                if delay is None:
                    raise ProviderUnavailableError(f"Telegram {method}: {description}")
                await asyncio.sleep(float(retry_after) if retry_after else delay)
                continue
            if status in (401, 403):
                raise AuthenticationError(f"Telegram {method}: {description}")
            raise PortError(f"Telegram {method}: {description}")

    async def aclose(self) -> None:
        await self.client.aclose()
