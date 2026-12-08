"""Anthropic agent runtime: Claude through the Anthropic SDK, no LangChain model layer.

The agent loop, policy checks and approvals are implemented here; the LangGraph
flow around it provides state, checkpoints and the approval pause.
"""
