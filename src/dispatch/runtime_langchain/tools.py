"""Neutral tools → LangChain tools."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from dispatch.tools import Tool, ToolError


def to_langchain(tool: Tool) -> BaseTool:
    async def run(**kwargs: Any) -> str:
        try:
            return await tool.run(kwargs)
        except ToolError as exc:
            raise ToolException(str(exc)) from exc

    return StructuredTool.from_function(
        coroutine=run,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_model,
        handle_tool_error=True,
        metadata={"external": tool.external, "capability": tool.capability.value},
    )
