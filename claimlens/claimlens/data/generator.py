"""Day 2 - synthetic claims generator (NumPy + Builder pattern).

Every column is a NumPy array. Row i of every array describes claim i
("parallel arrays", the same layout a DataFrame uses internally).
Rule for today: NO Python for-loops over rows inside build(). Vectorize everything.
"""
from __future__ import annotations

from dataclasses import dataclass, fields  # noqa: F401

import numpy as np

from claimlens.domain.models import ProductLine

PRODUCTS: tuple[ProductLine, ...] = tuple(ProductLine)              # code 0..3 -> ProductLine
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
        """ValueError if the columns don't all have the same length.
        Hint: dataclasses.fields(self) lists the fields; getattr(self, f.name) reads one."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def columns(self) -> dict[str, np.ndarray]:
        """{field name: array} for every field. Tomorrow this goes straight into pd.DataFrame(...)."""
        raise NotImplementedError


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
        """ValueError if n <= 0."""
        raise NotImplementedError

    def fraud_rate(self, rate: float) -> ClaimDatasetBuilder:
        """ValueError unless 0 <= rate < 0.5."""
        raise NotImplementedError

    def date_range(self, start: str, end: str) -> ClaimDatasetBuilder:
        """Store as np.datetime64(..., "D"). ValueError if end - start < 60 days
        (compare against np.timedelta64(60, "D"))."""
        raise NotImplementedError

    def seed(self, seed: int) -> ClaimDatasetBuilder:
        raise NotImplementedError

    def build(self) -> ClaimDataset:
        """Follow the steps in order. Each step is 1 to 3 lines of NumPy."""
        rng = np.random.default_rng(self._seed)
        n = self._n
        span = int((self._end - self._start) / np.timedelta64(1, "D"))   # days in range, as int

        # --- PER HOLDER (arrays of length n) ---
        # 1. product = rng.choice(len(PRODUCTS), size=n, p=PRODUCT_WEIGHTS).astype(np.int8)
        # 2. sum_insured = BASE_SUM_INSURED[product] * a uniform(0.5, 1.5) factor   <- fancy indexing
        # 3. policy_start = self._start + random ints in [0, span // 2) converted with .astype("timedelta64[D]")

        # --- EXPAND TO CLAIMS (arrays of length m) ---
        # 4. counts = rng.poisson(self._claims_per_holder, size=n)      # claims per holder, can be 0
        # 5. h = np.repeat(np.arange(n), counts)                         # holder index of each claim
        #    m = len(h). From here on, per-holder values for each claim are X[h]  (e.g. sum_insured[h])
        # 6. claim_date = policy_start[h] + a random offset between 0 and the days left until self._end
        #    Trick for "uniform within a different range per row": (rng.random(m) * remaining).astype(...)
        # 7. amount = lognormal with mean=np.log(0.03 * sum_insured[h]), sigma=0.8,
        #    capped at sum_insured[h] with np.minimum

        # --- PLANT FRAUD ---
        # 8. is_fraud = all False (np.zeros(m, dtype=bool))
        #    k = int(round(self._rate * m / (1.5 - 0.5 * self._rate)))
        #      (burst seeds add 2 extra fraud rows each; this formula lands the final rate on target)
        #    seeds = rng.choice(m, size=k, replace=False); mark them True
        # 9. Split seeds into 3 groups with np.array_split(seeds, [k // 4, k // 4 + (3 * k // 4) // 2]):
        #    burst (first quarter), inflated, early
        #    - inflated: amount x uniform(5, 10), still capped at sum insured
        #    - early:    claim_date = policy_start + random 0..EARLY_DAYS-1 days
        # 10. burst: rep = np.repeat(burst, 2) -> 2 copies of each burst seed.
        #     New rows: same holder (h[rep]), date = claim_date[rep] + 1..BURST_DAYS days
        #     (but never after self._end: np.minimum), amount ~ amount[rep] x uniform(0.8, 1.2), is_fraud True.
        #     Append them with np.concatenate. Re-cap all amounts at sum_insured[h].

        # --- FINISH ---
        # 11. order = np.argsort(claim_date, kind="stable"); reorder EVERY claim-level array with [order]
        # 12. return ClaimDataset(claim_id=np.arange(len(h)), holder_id=h, product_code=product[h], ...)
        raise NotImplementedError


def zscore_loop(values: list[float]) -> list[float]:
    """Pure Python, for the benchmark. Population std (divide by n). Constant input -> all zeros."""
    raise NotImplementedError


def zscore(a: np.ndarray) -> np.ndarray:
    """Vectorized: (a - mean) / std. Constant input -> np.zeros_like(a)."""
    raise NotImplementedError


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
