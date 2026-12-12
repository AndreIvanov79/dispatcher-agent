"""Deterministic chat models for the langchain runtime (offline demo and tests)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from operator import itemgetter
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from pydantic import BaseModel, ConfigDict, Field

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

Script = Callable[[list[BaseMessage]], AIMessage]


class ScriptedChatModel(BaseChatModel):
    script: Script
    seen_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        names = [getattr(t, "name", None) or getattr(t, "__name__", t) for t in tools]
        self.seen_kwargs.append({"tools": names, **kwargs})
        return self

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[BaseModel],
        *,
        include_raw: bool = False,
        method: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Like ChatOpenAI: `function_calling` forces a tool call, otherwise JSON schema."""
        if method == "function_calling":
            return super().with_structured_output(schema, include_raw=include_raw)
        llm = self.bind(
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            }
        )
        parser: PydanticOutputParser[BaseModel] = PydanticOutputParser(pydantic_object=schema)
        if not include_raw:
            return llm | parser
        parsed = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
        ).with_fallbacks(
            [RunnablePassthrough.assign(parsed=lambda _: None)], exception_key="parsing_error"
        )
        return RunnableMap(raw=llm) | parsed

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if kwargs:
            self.seen_kwargs.append(kwargs)
        return ChatResult(generations=[ChatGeneration(message=self.script(list(messages)))])


def to_turns(messages: list[BaseMessage]) -> list[Turn]:
    turns: list[Turn] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append(Turn("user", text=str(m.content)))
        elif isinstance(m, ToolMessage):
            turns.append(
                Turn("tool_result", text=str(m.content), name=m.name, is_error=m.status == "error")
            )
        elif isinstance(m, AIMessage):
            if m.text:
                turns.append(Turn("text", text=m.text))
            turns.extend(Turn("tool_call", name=c["name"], args=c["args"]) for c in m.tool_calls)
    return turns


def scenario_script(scenario: Scenario) -> Script:
    def script(messages: list[BaseMessage]) -> AIMessage:
        action = scenario(to_turns(messages))
        if isinstance(action, CallTool):
            step = sum(isinstance(m, AIMessage) for m in messages)
            call_id = f"call_{action.name}_{step}"
            return AIMessage(
                content="",
                tool_calls=[{"name": action.name, "args": action.args, "id": call_id}],
            )
        return AIMessage(content=action.text)

    return script


def extraction_script(extractor: Extractor = template_extraction) -> Script:
    def script(messages: list[BaseMessage]) -> AIMessage:
        text = next(m for m in messages if isinstance(m, HumanMessage)).text
        return AIMessage(content=json.dumps(extractor(text)))

    return script


def scripted_model(script: Script) -> ScriptedChatModel:
    return ScriptedChatModel(script=script)


def rules_model() -> BaseChatModel:
    """The negotiation step without a model (`negotiation.mode: rules`): it does what
    `list_offers` gives as the next step, through the same policies and approvals."""
    return scripted_model(scenario_script(SCENARIOS["negotiation"]))


def offline_model_factory(agent: str) -> BaseChatModel:
    if agent == "extraction":
        return scripted_model(extraction_script())
    if agent == "intake":
        return scripted_model(extraction_script(template_triage))
    if agent == "offer_intake":
        return scripted_model(extraction_script(template_offer))
    return scripted_model(scenario_script(SCENARIOS[agent]))
