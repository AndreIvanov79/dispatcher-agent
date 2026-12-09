from __future__ import annotations

from dispatch.evals import eval_extraction, eval_intake, print_report
from tests.conftest import TESTS, make_config


async def test_offline_evals_run_the_real_wiring(capsys: object) -> None:
    intake = await eval_intake(make_config(), offline=True, evals_dir=TESTS / "evals")
    assert intake.total.accuracy == 1.0 and len(intake.cases) == 7
    assert print_report("intake", intake) is True

    extraction = await eval_extraction(make_config(), offline=True, evals_dir=TESTS / "evals")
    by_name = {c.name: c for c in extraction.cases}
    tender = by_name["tender_starred_anon"].score
    assert tender is not None and tender.accuracy == 1.0
    # offline models read only template emails: the others are reported, not hidden
    assert by_name["broker_offer_freeform_anon"].error
    assert print_report("extraction", extraction) is False
