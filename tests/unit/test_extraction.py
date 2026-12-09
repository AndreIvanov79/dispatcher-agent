from datetime import datetime
from zoneinfo import ZoneInfo

from dispatch.domain import Direction, EquipmentType
from dispatch.extraction import ExtractedLoad, is_complete, run_template_parsers, to_load
from tests.conftest import fixture_text, golden


def test_template_parser_matches_golden(tender_text: str) -> None:
    parsed = run_template_parsers(tender_text)
    assert parsed is not None
    name, extracted = parsed
    assert name == "ab_tender"
    assert extracted.model_dump(mode="json") == golden("tender_starred_anon")["expected"]
    assert is_complete(extracted)


def test_template_parser_ignores_free_form_email() -> None:
    assert run_template_parsers(fixture_text("broker_offer_freeform_anon.txt")) is None


def test_to_load_converts_local_times_with_their_timezones(tender_text: str) -> None:
    _, extracted = run_template_parsers(tender_text)  # type: ignore[misc]
    load = to_load(extracted, tenant_id="t")
    assert load.direction is Direction.BROKERED
    assert load.equipment is EquipmentType.VAN
    assert load.rates.sell_rate == load.rates.linehaul == 1000
    assert load.refs.pymt_ref == "030100001"
    # 07:00 EASTERN on 2025-03-31 is daylight time, UTC-4
    pickup = load.origin.appointment.start  # type: ignore[union-attr]
    assert pickup == datetime(2025, 3, 31, 7, 0, tzinfo=ZoneInfo("America/New_York"))
    assert pickup.utcoffset().total_seconds() == -4 * 3600  # type: ignore[union-attr]
    # the deadline is quoted in CENTRAL time
    assert load.response_required_by.tzinfo.key == "America/Chicago"  # type: ignore[union-attr]
    assert load.low_confidence_fields == []


def test_missing_timezone_falls_back_to_state_and_is_flagged() -> None:
    data = golden("broker_offer_freeform_anon")["expected"]
    data["stops"][0]["timezone"] = None
    load = to_load(ExtractedLoad.model_validate(data), tenant_id="t")
    assert load.direction is Direction.CARRIER
    assert load.origin.appointment.start.tzinfo.key == "America/Los_Angeles"  # type: ignore[union-attr]
    assert "stops[0].timezone" in load.low_confidence_fields
    assert load.refs.po_numbers == ["7741203"]


def test_stop_numbers_from_the_model_are_normalised() -> None:
    """Seen live: Qwen numbered stops from 0. Order is kept, numbers become 1..N."""
    data = golden("tender_starred_anon")["expected"]
    pickup, delivery = data["stops"]
    for numbers, expected in (
        ((0, 1), ["pickup", "delivery"]),
        ((2, 2), ["pickup", "delivery"]),
        ((5, 3), ["delivery", "pickup"]),
    ):
        stops = [{**pickup, "sequence": numbers[0]}, {**delivery, "sequence": numbers[1]}]
        load = to_load(ExtractedLoad.model_validate({**data, "stops": stops}), tenant_id="t")
        assert [s.seq for s in load.stops] == [1, 2]
        assert [s.type.value for s in load.stops] == expected


def test_null_words_from_weaker_models_become_null() -> None:
    """Seen live on a free OpenRouter model: weight_lbs = 'None'."""
    data = golden("tender_starred_anon")["expected"]
    for word in ("None", "null", "N/A", ""):
        assert ExtractedLoad.model_validate({**data, "weight_lbs": word}).weight_lbs is None


def test_the_customer_is_a_company_not_a_role() -> None:
    from dispatch.extraction.mapping import company_name

    assert company_name("Example Brewing Transportation Coordinator") == "Example Brewing"
    assert company_name("Acme Logistics Team") == "Acme Logistics"
    assert company_name("ABC Carrier Rep") == "ABC Carrier"
    for kept in ("Example Brewing, Inc.", "XYZ Transportation", "Desk Co", "Coordinator", None):
        assert company_name(kept) == kept
