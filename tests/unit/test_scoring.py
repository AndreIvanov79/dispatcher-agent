from __future__ import annotations

import pytest

from dispatch.extraction import ExtractedLoad, run_template_parsers
from dispatch.extraction.scoring import same, score
from tests.conftest import fixture_text, golden


def test_the_template_parser_is_exact_on_its_golden_case() -> None:
    parsed = run_template_parsers(fixture_text("tender_starred_anon.txt"))
    assert parsed is not None
    result = score(parsed[1], golden("tender_starred_anon")["expected"])
    assert result.misses == [] and result.accuracy == 1.0


def test_misses_are_named_and_counted() -> None:
    expected = golden("broker_offer_freeform_anon")["expected"]
    data = {**expected, "weight_lbs": 40000, "commodity": "grapes"}  # loose name still matches
    data["stops"] = [{**expected["stops"][0], "timezone": None}]  # the delivery is missing
    result = score(ExtractedLoad.model_validate(data), expected)
    fields = [path for path, _, _ in result.misses]
    assert fields[:2] == ["weight_lbs", "stops[1].timezone"]
    assert sum(f.startswith("stops[2].") for f in fields) == 10  # the whole stop counts
    assert result.total == 9 + 1 + 20  # top fields, one reference, two stops


def test_an_invented_stop_costs_a_point() -> None:
    expected = golden("broker_offer_freeform_anon")["expected"]
    extra = {**expected["stops"][1], "sequence": 3}
    data = {**expected, "stops": [*expected["stops"], extra]}
    result = score(ExtractedLoad.model_validate(data), expected)
    assert result.misses == [("stops[3]", None, "unexpected stop")]


@pytest.mark.parametrize(
    ("name", "expected", "got", "match"),
    [
        ("phone", "(315) 555-0100", "315.555.0100", True),
        ("phone", "3155550100", "3155550199", False),
        ("linehaul_rate_usd", 1850.0, 1850, True),
        ("customer_name", "Northwind Logistics", "Northwind Logistics, MC 000001", True),
        ("city", "Fresno", "fresno ", True),
        ("city", "Fresno", "Phoenix", False),
        ("shipment_id", None, None, True),
        ("shipment_id", None, "INVENTED-1", False),
    ],
)
def test_comparison_rules(name: str, expected: object, got: object, match: bool) -> None:
    assert same(name, expected, got) is match
