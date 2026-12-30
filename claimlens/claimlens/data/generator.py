from __future__ import annotations
from dataclasses import dataclass, fields
import numpy as np
from claimlens.domain.models import ProductLine


PRODUCTS = np.array([p for p in ProductLine], dtype=ProductLine)              # code 0..3 -> ProductLine
PRODUCT_WEIGHTS = np.array([0.45, 0.30, 0.15, 0.10])                 # motor, health, travel, home
BASE_SUM_INSURED = np.array([500_000.0, 1_000_000.0, 200_000.0, 3_000_000.0])
EARLY_DAYS = 15      # "early" fraud: claim within 15 days of policy start
BURST_DAYS = 10      # "burst" fraud: 2 extra claims within 10 days of the original


@dataclass(frozen=True)
class ClaimDataset:
    claim_id: np.ndarray       # int, 0..m-1
    holder_id: np.ndarray      # int
    product_code: np.ndarray   # int8, index into PRODUCTS
    policy_start: np.ndarray   # datetime64[D]
    sum_insured: np.ndarray    # float64
    claim_date: np.ndarray     # datetime64[D]
    amount: np.ndarray         # float64
    is_fraud: np.ndarray       # bool

    def __post_init__(self):
        """Raises ValueError if the columns don't all have the same length."""
        lens = set()
        for field in fields(self):
            lens.add(len(getattr(self, field.name)))
        if len(lens) > 1:
            raise ValueError("All the columns don't have the same length!")

    def __len__(self) -> int:
        return len(self.claim_id)

    def columns(self) -> dict[str, np.ndarray]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


class ClaimDatasetBuilder:
    """Fluent Builder:
        ClaimDatasetBuilder().policyholders(10_000).fraud_rate(0.03) \
            .date_range("2025-01-01", "2026-12-01").seed(42).build()
    Every setter validates, stores, and returns self. Sensible defaults mean build() works with no setters."""

    def __init__(self):
        self._n = 10_000
        self._rate = 0.03
        self._start = np.datetime64("2025-01-01")
        self._end = np.datetime64("2026-12-01")
        self._seed = None
        self._claims_per_holder = 1.5

    def policyholders(self, n: int) -> ClaimDatasetBuilder:
        if n <= 0:
            raise ValueError("The number of policy holders cannot be less than 1.")
        self._n = n
        return self

    def fraud_rate(self, rate: float) -> ClaimDatasetBuilder:
        if not (rate >= 0 and rate < 0.5):
            raise ValueError("The rate must lie between 0 to 0.5!")
        self._rate = rate
        return self

    def date_range(self, start: str, end: str) -> ClaimDatasetBuilder:
        if np.datetime64(end, "D") - np.datetime64(start, "D") < np.timedelta64(60, "D"):
            raise ValueError("The date range cannot be less than 60 days!")
        self._start = np.datetime64(start, "D")
        self._end = np.datetime64(end, "D")
        return self

    def seed(self, seed: int) -> ClaimDatasetBuilder:
        self._seed = seed
        return self

    def build(self) -> ClaimDataset:
        rng = np.random.default_rng(self._seed)
        n = self._n
        span = int((self._end - self._start) / np.timedelta64(1, "D"))   # days in range, as int

        # --- PER HOLDER (arrays of length n) ---
        product = rng.choice(len(PRODUCTS), size=n, p=PRODUCT_WEIGHTS).astype(np.int8)
        sum_insured = BASE_SUM_INSURED[product] * rng.uniform(0.5, 1.5, size=n)
        policy_start = self._start + rng.integers(0, (span // 2) + 1, size=n).astype("timedelta64[D]")

        # --- EXPAND TO CLAIMS (arrays of length m) ---
        counts = rng.poisson(self._claims_per_holder, size=n)      # claims per holder, can be 0
        h = np.repeat(np.arange(n), counts)                         # holder index of each claim
        m = len(h)
        remaining = ((self._end - policy_start[h]) / np.timedelta64(1, "D")).astype(np.int64)
        claim_date = policy_start[h] + (rng.random(m) * remaining).astype("timedelta64[D]")
        amount = rng.lognormal(mean=np.log(0.03 * sum_insured[h]), sigma=0.8)
        amount = np.minimum(amount, sum_insured[h])

        # --- PLANT FRAUD ---
        is_fraud = np.zeros(m, dtype=bool)
        k = int(round(self._rate * m / (1.5 - 0.5 * self._rate)))
        seeds = rng.choice(m, size=k, replace=False)
        is_fraud[seeds] = True
        burst, inflated, early = np.array_split(seeds, [k // 4, k // 4 + (3 * k // 4) // 2])
        si = sum_insured[h]
        amount[inflated] = np.minimum(amount[inflated] * rng.uniform(5, 10, len(inflated)), si[inflated])
        claim_date[early] = policy_start[h[early]] + rng.integers(0, EARLY_DAYS, len(early)).astype("timedelta64")
        rep = np.repeat(burst, 2)
        new_h = h[rep]
        new_amount = amount[rep] * rng.uniform(0.8, 1.2, len(rep))
        fraud = np.ones(len(rep), dtype=bool)
        new_dates = np.minimum(claim_date[rep] + rng.integers(1, BURST_DAYS + 1, len(rep)), self._end)
        #     Append them with np.concatenate. Re-cap all amounts at sum_insured[h].
        h = np.concatenate([h, new_h])
        claim_date = np.concatenate([claim_date, new_dates])
        amount = np.concatenate([amount, new_amount])
        is_fraud = np.concatenate([is_fraud, fraud])
        amount = np.minimum(amount, sum_insured[h])

        # --- FINISH ---
        order = np.argsort(claim_date, kind="stable")
        h, claim_date, amount, is_fraud = h[order], claim_date[order], amount[order], is_fraud[order]
        return ClaimDataset(claim_id=np.arange(len(h)), holder_id=h, product_code=product[h], 
                            policy_start=policy_start[h], sum_insured=sum_insured[h], claim_date=claim_date,
                            amount=amount, is_fraud=is_fraud)


def zscore_loop(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    std = (sum([(v - mean) ** 2 for v in values]) / len(values)) ** 0.5
    if std == 0:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


def zscore(a: np.ndarray) -> np.ndarray:
    """Vectorized: (a - mean) / std. Constant input -> np.zeros_like(a)."""
    np_array = np.asarray(a, dtype=np.float64)
    if np_array.std() == 0:
        return np.zeros_like(np_array)
    np_array = (np_array - np_array.mean()) / np_array.std()
    return np_array


def zscore_by_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """z-score of each value WITHIN its group (groups = small non-negative ints), no loops.
    Tomorrow Pandas does this with groupby().transform(); today you see what it does underneath.
    Recipe:
      counts = np.bincount(groups)
      sums   = np.bincount(groups, weights=values)        -> mean per group
      sq     = np.bincount(groups, weights=values ** 2)   -> var = sq/counts - mean**2
      broadcast back to rows with mean[groups], std[groups]
    Groups with std 0 (e.g. one member) -> 0.0, never a division by zero."""
    raise NotImplementedError
