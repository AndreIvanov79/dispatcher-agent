"""A scripted stand-in for the Anthropic Messages API (offline demo and tests).

It answers over the real HTTP interface (an `httpx2` mock transport behind the
real `AsyncAnthropic` client), streaming SSE when asked, so the runtime's request
building, stream parsing and tool loop all run unchanged. Replies come from the
same scenarios the langchain runtime's fake model uses.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from dispatch.testing.scenarios import (
    SCENARIOS,
    CallTool,
    Extractor,
    Scenario,
    Turn,
    template_extraction,
    template_offer,
    template_triage,
)

Reply = dict[str, Any]  # {"content": [...], "stop_reason": ..., optional "stop_details", "model"}
Responder = Callable[[str, dict[str, Any]], Reply | None]  # (agent, request body) → override


def agent_for(body: dict[str, Any]) -> str:
    if fmt := (body.get("output_config") or {}).get("format"):
        fields = fmt.get("schema", {}).get("properties", {})
        if "is_offer" in fields:
            return "offer_intake"
        return "intake" if "category" in fields else "extraction"
    names = {t["name"] for t in body.get("tools", [])}
    if "accept_tender" in names:
        return "shipper_desk"
    if "post_load" in names:
        return "loadboard"
    if "book_carrier" in names:
        return "negotiation"
    if "propose_shortlist" in names:
        return "truck_dispatch"
    return "unknown"


def to_turns(messages: list[dict[str, Any]]) -> list[Turn]:
    turns: list[Turn] = []
    names: dict[str, str] = {}
    for message in messages:
        content = message["content"]
        blocks: list[dict[str, Any]] = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        for block in blocks:
            kind = block["type"]
            if message["role"] == "user" and kind == "text":
                turns.append(Turn("user", text=block["text"]))
            elif kind == "text":
                turns.append(Turn("text", text=block["text"]))
            elif kind == "tool_use":
                names[block["id"]] = block["name"]
                turns.append(Turn("tool_call", name=block["name"], args=block["input"]))
            elif kind == "tool_result":
                text = block["content"]
                if not isinstance(text, str):
                    text = "".join(part.get("text", "") for part in text)
                turns.append(
                    Turn(
                        "tool_result",
                        text=text,
                        name=names.get(block["tool_use_id"]),
                        is_error=bool(block.get("is_error")),
                    )
                )
    return turns


class FakeAnthropicAPI:
    def __init__(
        self,
        *,
        scenarios: dict[str, Scenario] | None = None,
        extractor: Extractor = template_extraction,
        triager: Extractor = template_triage,
        offer_reader: Extractor = template_offer,
        responder: Responder | None = None,
    ) -> None:
        self.scenarios = scenarios or SCENARIOS
        self.extractor = extractor
        self.triager = triager
        self.offer_reader = offer_reader
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []

    # --- HTTP ------------------------------------------------------------------------

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        agent = agent_for(body)
        reply = (self.responder and self.responder(agent, body)) or self._default(agent, body)
        message = self._message(body, reply)
        if body.get("stream"):
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(message)
            )
        return httpx2.Response(200, json=message)

    def client(self) -> AsyncAnthropic:
        return AsyncAnthropic(
            api_key="offline",
            base_url="https://fake-anthropic.invalid",
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self)),
            max_retries=0,
        )

    def requests_for(self, agent: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if agent_for(r) == agent]

    # --- replies ---------------------------------------------------------------------

    def _default(self, agent: str, body: dict[str, Any]) -> Reply:
        n = uuid.uuid4().hex[:12]  # unique across processes, like real ids
        thinking = {"type": "thinking", "thinking": "", "signature": f"sig-{agent}-{n}"}
        if agent in ("extraction", "intake", "offer_intake"):
            text = "\n".join(t.text for t in to_turns(body["messages"]) if t.kind == "user")
            answer = {"extraction": self.extractor, "intake": self.triager,
                      "offer_intake": self.offer_reader}[agent]  # fmt: skip
            payload = json.dumps(answer(text))
            return {
                "content": [thinking, {"type": "text", "text": payload}],
                "stop_reason": "end_turn",
            }
        scenario = self.scenarios.get(agent) or self.scenarios["*"]  # "*": any agent
        action = scenario(to_turns(body["messages"]))
        if isinstance(action, CallTool):
            call = {
                "type": "tool_use",
                "id": f"toolu_{agent}_{n}",
                "name": action.name,
                "input": action.args,
            }
            return {"content": [thinking, call], "stop_reason": "tool_use"}
        return {
            "content": [thinking, {"type": "text", "text": action.text}],
            "stop_reason": "end_turn",
        }

    def _message(self, body: dict[str, Any], reply: Reply) -> dict[str, Any]:
        return {
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "role": "assistant",
            "model": reply.get("model", body["model"]),
            "content": reply["content"],
            "stop_reason": reply["stop_reason"],
            "stop_sequence": None,
            "stop_details": reply.get("stop_details"),
            "usage": {"input_tokens": 100, "output_tokens": 20, **reply.get("usage", {})},
        }


def _sse(message: dict[str, Any]) -> bytes:
    events: list[tuple[str, dict[str, Any]]] = []
    start = {**message, "content": [], "stop_reason": None, "stop_details": None}
    start["usage"] = {**message["usage"], "output_tokens": 1}
    events.append(("message_start", {"type": "message_start", "message": start}))
    for i, block in enumerate(message["content"]):
        kind = block["type"]
        deltas: list[dict[str, Any]] = []
        opening: dict[str, Any]
        if kind == "text":
            opening = {"type": "text", "text": ""}
            deltas.append({"type": "text_delta", "text": block["text"]})
        elif kind == "thinking":
            opening = {"type": "thinking", "thinking": "", "signature": ""}
            if block["thinking"]:
                deltas.append({"type": "thinking_delta", "thinking": block["thinking"]})
            deltas.append({"type": "signature_delta", "signature": block["signature"]})
        elif kind == "tool_use":
            opening = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas.append({"type": "input_json_delta", "partial_json": json.dumps(block["input"])})
        else:  # e.g. fallback: arrives whole
            opening = block
        events.append(
            (
                "content_block_start",
                {"type": "content_block_start", "index": i, "content_block": opening},
            )
        )
        events.extend(
            ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})
            for d in deltas
        )
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    delta = {
        "stop_reason": message["stop_reason"],
        "stop_sequence": None,
        "stop_details": message["stop_details"],
    }
    usage = {"output_tokens": message["usage"]["output_tokens"]}
    if "iterations" in message["usage"]:
        usage["iterations"] = message["usage"]["iterations"]
    events.append(("message_delta", {"type": "message_delta", "delta": delta, "usage": usage}))
    events.append(("message_stop", {"type": "message_stop"}))
    return b"".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events
    )
