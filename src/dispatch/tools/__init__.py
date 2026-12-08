"""Framework-neutral tools over ports.

Tool names and arguments are stable; which provider serves a call is decided by
the tenant config. Tools whose capability no configured provider offers are not
built at all, so the agent never sees them.
"""

from dispatch.tools.base import Tool, ToolError, make_tool
from dispatch.tools.catalog import TOOL_SPECS, ToolSpec, available_tool_names, build_tools

__all__ = [
    "TOOL_SPECS",
    "Tool",
    "ToolError",
    "ToolSpec",
    "available_tool_names",
    "build_tools",
    "make_tool",
]
