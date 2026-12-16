from datetime import date
import pytest
from claimlens.domain.models import Policy, ProductLine

@pytest.fixture
def motor_policy():
    return Policy("P1", "H1", ProductLine.MOTOR, date(2026, 1, 1), 500_000.0)
