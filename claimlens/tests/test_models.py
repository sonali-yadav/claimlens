from dataclasses import FrozenInstanceError
from datetime import date
import pytest
from claimlens.domain.models import Claim, ClaimStatus, Policy, ProductLine

def test_claim_rejects_non_positive_amount():
    with pytest.raises(ValueError):
        Claim("C1", "P1", "H1", ProductLine.MOTOR, date(2026, 2, 1), 0)

def test_policy_rejects_non_positive_sum_insured():
    with pytest.raises(ValueError):
        Policy("P1", "H1", ProductLine.MOTOR, date(2026, 1, 1), -1)

def test_file_copies_fields_from_policy(motor_policy):
    c = Claim.file(motor_policy, "C1", date(2026, 2, 1), 10_000)
    assert (c.policy_id, c.holder_id, c.product) == ("P1", "H1", ProductLine.MOTOR)
    assert c.status is ClaimStatus.SUBMITTED

def test_file_rejects_claim_before_policy_start(motor_policy):
    with pytest.raises(ValueError):
        Claim.file(motor_policy, "C1", date(2025, 12, 31), 10_000)

def test_file_rejects_amount_above_sum_insured(motor_policy):
    with pytest.raises(ValueError):
        Claim.file(motor_policy, "C1", date(2026, 2, 1), 600_000)

def test_claim_is_immutable(motor_policy):
    c = Claim.file(motor_policy, "C1", date(2026, 2, 1), 10_000)
    with pytest.raises(FrozenInstanceError):
        c.amount = 1

def test_with_status_returns_new_object(motor_policy):
    c = Claim.file(motor_policy, "C1", date(2026, 2, 1), 10_000)
    flagged = c.with_status(ClaimStatus.FLAGGED)
    assert flagged.status is ClaimStatus.FLAGGED
    assert c.status is ClaimStatus.SUBMITTED

def test_equal_claims_are_equal_and_hashable(motor_policy):
    a = Claim.file(motor_policy, "C1", date(2026, 2, 1), 10_000)
    b = Claim.file(motor_policy, "C1", date(2026, 2, 1), 10_000)
    assert a == b and len({a, b}) == 1

def test_enum_values_are_strings():
    assert ProductLine("motor") is ProductLine.MOTOR
    assert f"{ProductLine.HEALTH}" == "health"
