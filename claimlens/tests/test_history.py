from datetime import date, timedelta
import pytest
from claimlens.domain.history import ClaimHistory
from claimlens.domain.models import Claim

START = date(2026, 3, 1)

@pytest.fixture
def claim_on(motor_policy):
    counter = iter(range(1, 1000))
    def _make(day: int) -> Claim:
        return Claim.file(motor_policy, f"C{next(counter)}", START + timedelta(days=day), 1_000)
    return _make

def test_unknown_holder_counts_zero_and_is_not_created():
    h = ClaimHistory()
    assert h.count_recent("NOBODY", START) == 0
    assert "NOBODY" not in h.holders()

def test_claims_inside_window_are_counted(claim_on):
    h = ClaimHistory(window_days=30)
    for d in (0, 10, 20):
        h.add(claim_on(d))
    assert h.count_recent("H1", START + timedelta(days=20)) == 3

@pytest.mark.parametrize("days_later, expected", [(29, 1), (30, 0)])
def test_window_edge(claim_on, days_later, expected):
    h = ClaimHistory(window_days=30)
    h.add(claim_on(0))
    assert h.count_recent("H1", START + timedelta(days=days_later)) == expected

def test_adding_a_new_claim_evicts_old_ones(claim_on):
    h = ClaimHistory(window_days=30)
    h.add(claim_on(0))
    h.add(claim_on(45))
    assert h.count_recent("H1", START + timedelta(days=45)) == 1

def test_out_of_order_claim_is_rejected(claim_on):
    h = ClaimHistory()
    h.add(claim_on(10))
    with pytest.raises(ValueError):
        h.add(claim_on(5))
