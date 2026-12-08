import pytest

from dispatch.policies import ActionPolicy, Mode, PolicySet, Rule


@pytest.fixture
def policies() -> PolicySet:
    return PolicySet(
        actions={
            "post_load": ActionPolicy(
                mode=Mode.APPROVE,
                deny_if=[Rule(arg="rate", op="gt", value=10000)],
                auto_if=[Rule(arg="rate", op="lte", value="800")],
            ),
            "send_message": ActionPolicy(mode=Mode.DENY),
        }
    )


def test_deny_rule_wins(policies: PolicySet) -> None:
    assert policies.decide("post_load", {"rate": 12000}, external=True).mode is Mode.DENY


def test_auto_rule_skips_approval(policies: PolicySet) -> None:
    assert policies.decide("post_load", {"rate": 750.5}, external=True).mode is Mode.AUTO


def test_otherwise_needs_approval(policies: PolicySet) -> None:
    decision = policies.decide("post_load", {"rate": 950}, external=True)
    assert decision.mode is Mode.APPROVE
    assert "explicit policy" in decision.reason


def test_defaults_by_kind(policies: PolicySet) -> None:
    assert policies.decide("accept_tender", {}, external=True).mode is Mode.APPROVE
    assert policies.decide("get_load", {}, external=False).mode is Mode.AUTO


def test_explicit_deny(policies: PolicySet) -> None:
    assert policies.decide("send_message", {"text": "hi"}, external=True).mode is Mode.DENY


@pytest.mark.parametrize(
    ("rule", "args", "expected"),
    [
        (Rule(arg="a.b", op="eq", value=1), {"a": {"b": "1.0"}}, True),
        (Rule(arg="board", op="in", value=["dat", "truckstop"]), {"board": "dat"}, True),
        (Rule(arg="board", op="not_in", value=["dat"]), {"board": "dat"}, False),
        (Rule(arg="note", op="missing"), {"note": None}, True),
        (Rule(arg="note", op="exists"), {}, False),
        (Rule(arg="rate", op="lt", value=5), {"rate": "abc"}, False),
        (Rule(arg="rate", op="gte", value=5), {}, False),
    ],
)
def test_rule_ops(rule: Rule, args: dict, expected: bool) -> None:
    assert rule.matches(args) is expected


def test_policy_file_cannot_contain_unknown_keys() -> None:
    with pytest.raises(ValueError):
        PolicySet.model_validate({"actions": {"x": {"mode": "auto", "when": "rate < 5"}}})
