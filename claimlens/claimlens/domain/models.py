from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum


class ProductLine(StrEnum):
    MOTOR = "motor"
    HEALTH = "health"
    TRAVEL = "travel"
    HOME = "home"


class ClaimStatus(StrEnum):
    SUBMITTED = "submitted"
    APPROVED = "approved"
    REJECTED = "rejected"
    FLAGGED = "flagged"


@dataclass(frozen=True, slots=True)
class Policyholder:
    holder_id: str
    name: str
    city: str


@dataclass(frozen=True, slots=True)
class Policy:
    policy_id: str
    holder_id: str
    product: ProductLine
    start_date: date
    sum_insured: float

    def __post_init__(self):
        if self.sum_insured <= 0:
            raise ValueError("Sum insured must be greater than zero.")


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    policy_id: str
    holder_id: str
    product: ProductLine
    claim_date: date
    amount: float
    status: ClaimStatus = ClaimStatus.SUBMITTED

    def __post_init__(self):
        if self.amount <= 0:
            raise ValueError("Claim amount must be greater than zero")

    @classmethod
    def file(cls, policy: Policy, claim_id: str, claim_date: date, amount: float) -> Claim:
        """File a claim from a Policy"""
        if claim_date < policy.start_date:
            raise ValueError("Claim date cannot be before policy start date.")
        if amount > policy.sum_insured:
            raise ValueError("Claim amount cannot exceed policy sum insured.")
        return cls(
            claim_id=claim_id,
            policy_id=policy.policy_id,
            holder_id=policy.holder_id,
            product=policy.product,
            claim_date=claim_date,
            amount=amount,
        )

    def with_status(self, status: ClaimStatus) -> Claim:
        """Return a NEW Claim with the given status"""
        return replace(self, status=status)
