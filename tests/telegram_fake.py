"""A fake Telegram Bot API behind httpx.MockTransport."""

from __future__ import annotations

import json
import re
from email.parser import BytesParser
from email.policy import default
from typing import Any
from urllib.parse import parse_qsl

import httpx

TOKEN = "123456:TEST-token"


class FakeTelegram:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.updates: list[dict[str, Any]] = []
        self.fail: list[dict[str, Any]] = []  # error bodies for the next calls
        self.never_started: set[str] = set()  # chats of people who never wrote to the bot
        self.next_message_id = 100
        self.next_update_id = 1

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    # --- what tests look at ----------------------------------------------------------

    def sent(self, method: str) -> list[dict[str, Any]]:
        return [data for name, data in self.calls if name == method]

    def buttons(self, data: dict[str, Any]) -> list[tuple[str, str]]:
        markup = json.loads(data.get("reply_markup") or '{"inline_keyboard": []}')
        return [(b["text"], b["callback_data"]) for row in markup["inline_keyboard"] for b in row]

    def press(self, user_id: int, data: str, message: dict[str, Any]) -> None:
        self.updates.append(
            {
                "update_id": self._update_id(),
                "callback_query": {
                    "id": f"cb{len(self.updates)}",
                    "from": {"id": user_id},
                    "data": data,
                    "message": {
                        "message_id": message["message_id"],
                        "chat": {"id": int(message["chat_id"])},
                        "text": message["text"],
                    },
                },
            }
        )

    def say(self, user_id: int, text: str) -> None:
        update_id = self._update_id()
        self.updates.append(
            {
                "update_id": update_id,
                "message": {"message_id": 500 + update_id, "from": {"id": user_id},
                            "chat": {"id": user_id}, "text": text},
            }
        )  # fmt: skip

    def _update_id(self) -> int:
        self.next_update_id += 1
        return self.next_update_id

    # --- HTTP ------------------------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        match = re.fullmatch(r"/bot([^/]+)/(\w+)", request.url.path)
        assert match, request.url.path
        token, method = match.groups()
        if token != TOKEN:
            return httpx.Response(401, json={"ok": False, "error_code": 401,
                                             "description": "Unauthorized"})  # fmt: skip
        if self.fail:
            body = self.fail.pop(0)
            return httpx.Response(body["error_code"], json={"ok": False, **body})
        data = _form(request)
        self.calls.append((method, data))
        if method == "getUpdates":
            offset = int(data.get("offset") or 0)
            return _ok([u for u in self.updates if u["update_id"] >= offset])
        if method in ("sendMessage", "sendDocument"):
            if str(data.get("chat_id")) in self.never_started:
                description = "Forbidden: bot can't initiate conversation with a user"
                return httpx.Response(403, json={"ok": False, "error_code": 403,
                                                 "description": description})  # fmt: skip
            self.next_message_id += 1
            data["message_id"] = self.next_message_id
            return _ok({"message_id": self.next_message_id,
                        "chat": {"id": int(data["chat_id"])}})  # fmt: skip
        if method == "getMe":
            return _ok({"id": 42, "is_bot": True, "username": "acme_dispatch_bot"})
        return _ok(True)


def _ok(result: Any) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "result": result})


def _form(request: httpx.Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    body = request.read()
    if content_type.startswith("multipart/form-data"):
        msg = BytesParser(policy=default).parsebytes(
            f"Content-Type: {content_type}\r\n\r\n".encode() + body
        )
        data: dict[str, Any] = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            payload = part.get_payload(decode=True)
            if part.get_filename():
                data[str(name)] = {"filename": part.get_filename(), "content": payload}
            else:
                data[str(name)] = payload.decode() if isinstance(payload, bytes) else payload
        return data
    return dict(parse_qsl(body.decode()))
