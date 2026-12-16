from datetime import date
from claimlens.domain.models import Claim, Policy, ProductLine
from claimlens.domain.stats import ClaimStats

def _claims():
    motor = Policy("P1", "H1", ProductLine.MOTOR, date(2026, 1, 1), 100_000)
    health = Policy("P2", "H2", ProductLine.HEALTH, date(2026, 1, 1), 100_000)
    yield Claim.file(motor, "C1", date(2026, 2, 1), 1_000)
    yield Claim.file(motor, "C2", date(2026, 2, 5), 2_000)
    yield Claim.file(health, "C3", date(2026, 2, 7), 5_000)

def test_accepts_a_generator_and_counts_everything():
    stats = ClaimStats(_claims())
    assert stats.per_holder["H1"] == 2
    assert stats.per_holder["H2"] == 1
    assert sum(len(v) for v in stats.by_product.values()) == 3

def test_top_claimants():
    assert ClaimStats(_claims()).top_claimants(1) == [("H1", 2)]

def test_missing_holder_counts_zero():
    assert ClaimStats(_claims()).per_holder["NOBODY"] == 0

def test_total_by_product():
    assert ClaimStats(_claims()).total_by_product() == {
        ProductLine.MOTOR: 3_000, ProductLine.HEALTH: 5_000}
