import pytest

from dispatch.config import AGENTS, TenantConfig
from dispatch.ports.base import Port
from dispatch.registry import available_providers, build_providers
from dispatch.tools import TOOL_SPECS, ToolError, available_tool_names, build_tools
from tests.conftest import make_config


def test_example_tenant_config_is_valid() -> None:
    cfg = TenantConfig.from_yaml("config/tenant.example.yaml")
    assert cfg.agent_runtime == "langchain"
    assert cfg.agent_runtime_overrides == {}
    qwen = cfg.langchain.model_for("shipper_desk")
    assert (qwen.provider, qwen.model, qwen.api_key_env) == (
        "openai",
        "qwen-plus",
        "DASHSCOPE_API_KEY",
    )
    assert cfg.anthropic.model_for("shipper_desk").effort == "high"
    assert cfg.anthropic.model_for("unknown").model == "claude-opus-5-5"


def test_runtime_defaults() -> None:
    cfg = make_config()
    assert cfg.agent_runtime == "langchain"
    assert {agent: cfg.runtime_for(agent) for agent in AGENTS} == dict.fromkeys(AGENTS, "langchain")
    claude = cfg.anthropic.model_for("extraction")
    assert (claude.model, claude.effort, claude.refusal_fallback) == (
        "claude-opus-5-5",
        "medium",
        True,
    )
    assert cfg.langchain.model_for("extraction").model is None


def test_bad_agent_settings_fail_at_load_time() -> None:
    with pytest.raises(ValueError, match="effort"):
        make_config(anthropic={"agents": {"loadboard": {"effort": "extreme"}}})
    with pytest.raises(ValueError, match="structured_output"):
        make_config(langchain={"agents": {"default": {"structured_output": "maybe"}}})


def test_runtime_overrides() -> None:
    cfg = make_config(agent_runtime_overrides={"shipper_desk": "anthropic"})
    assert cfg.runtime_for("shipper_desk") == "anthropic"
    assert cfg.runtime_for("extraction") == "langchain"
    with pytest.raises(ValueError, match="unknown agent"):
        make_config(agent_runtime_overrides={"dispatcher": "anthropic"})
    with pytest.raises(ValueError, match="agent_runtime"):
        make_config(agent_runtime="langgraph")


def test_every_port_has_a_mock() -> None:
    for port in Port:
        if port is not Port.STORAGE:
            assert "mock" in available_providers(port), port


def test_tools_follow_configured_capabilities() -> None:
    cfg = make_config(providers={"rates": [{"provider": "mock"}]})
    providers = build_providers(cfg)
    names = available_tool_names(providers)
    assert "get_market_rate" in names
    assert "post_load" not in names  # no load board configured
    built = build_tools(providers, cfg, ["get_load", "post_load"])
    assert [t.name for t in built] == ["get_load"]


def test_external_tools_are_marked() -> None:
    cfg = make_config()
    tools = {t.name: t for t in build_tools(build_providers(cfg), cfg, list(TOOL_SPECS))}
    assert tools["post_load"].external is True
    assert tools["post_load"].capability.value == "loadboard.post_load"
    assert tools["get_load"].external is False


def test_tool_schema_comes_from_the_signature() -> None:
    cfg = make_config()
    (post,) = build_tools(build_providers(cfg), cfg, ["post_load"])
    schema = post.input_schema()
    assert schema["required"] == ["load_id", "rate"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["rate"]["description"].startswith("All-in rate")
    assert post.description.startswith("Post the load")


async def test_tool_errors_are_readable_for_the_model() -> None:
    cfg = make_config()
    (get_load,) = build_tools(build_providers(cfg), cfg, ["get_load"])
    with pytest.raises(ToolError, match="invalid arguments for get_load: load_id"):
        await get_load.run({})
    with pytest.raises(ToolError, match="NotFoundError"):
        await get_load.run({"load_id": "ld_missing"})


def test_unknown_provider_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown loadboard provider 'nope'"):
        build_providers(make_config(providers={"loadboard": [{"provider": "nope"}]}))


def test_storage_must_not_be_listed_under_providers() -> None:
    with pytest.raises(ValueError, match="storage"):
        make_config(providers={"storage": [{"provider": "memory"}]})
