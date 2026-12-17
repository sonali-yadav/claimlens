import numpy as np
import pytest
from claimlens.data.generator import (
    PRODUCTS, ClaimDataset, ClaimDatasetBuilder, zscore, zscore_by_group, zscore_loop)

def small(seed=42, rate=0.03, n=10_000):
    return (ClaimDatasetBuilder().policyholders(n).fraud_rate(rate)
            .date_range("2025-01-01", "2026-12-01").seed(seed).build())

@pytest.fixture(scope="module")
def ds():
    return small()

# --- Builder ---
def test_fluent_methods_return_the_builder():
    b = ClaimDatasetBuilder()
    assert b.policyholders(10) is b
    assert b.fraud_rate(0.1) is b
    assert b.date_range("2025-01-01", "2025-12-31") is b
    assert b.seed(1) is b

@pytest.mark.parametrize("call", [
    lambda b: b.policyholders(0),
    lambda b: b.fraud_rate(-0.1),
    lambda b: b.fraud_rate(0.5),
    lambda b: b.date_range("2025-06-01", "2025-01-01"),
    lambda b: b.date_range("2025-01-01", "2025-01-15"),
])
def test_invalid_config_raises(call):
    with pytest.raises(ValueError):
        call(ClaimDatasetBuilder())

def test_defaults_build_without_any_config():
    assert len(ClaimDatasetBuilder().seed(0).build()) > 0

# --- Dataset container ---
def test_dataset_rejects_mismatched_lengths():
    cols = {k: np.arange(3) for k in ClaimDataset.__dataclass_fields__}
    cols["amount"] = np.arange(2)
    with pytest.raises(ValueError):
        ClaimDataset(**cols)

def test_columns_returns_every_field(ds):
    assert set(ds.columns()) == set(ClaimDataset.__dataclass_fields__)

# --- Reproducibility ---
def test_same_seed_same_data():
    a, b = small(seed=7, n=2_000), small(seed=7, n=2_000)
    for name, col in a.columns().items():
        np.testing.assert_array_equal(col, b.columns()[name], err_msg=name)

def test_different_seed_different_data():
    assert not np.array_equal(small(seed=1, n=2_000).amount, small(seed=2, n=2_000).amount)

# --- Data shape and invariants ---
def test_dtypes(ds):
    assert ds.claim_date.dtype == np.dtype("datetime64[D]")
    assert ds.policy_start.dtype == np.dtype("datetime64[D]")
    assert ds.amount.dtype == np.float64
    assert ds.is_fraud.dtype == np.bool_

def test_claim_ids_are_unique(ds):
    assert len(np.unique(ds.claim_id)) == len(ds)

def test_product_codes_are_valid(ds):
    assert ds.product_code.min() >= 0 and ds.product_code.max() < len(PRODUCTS)

def test_amounts_positive_and_within_sum_insured(ds):
    assert np.all(ds.amount > 0)
    assert np.all(ds.amount <= ds.sum_insured)

def test_dates_are_consistent(ds):
    assert np.all(ds.claim_date >= ds.policy_start)
    assert np.all(ds.policy_start >= np.datetime64("2025-01-01"))
    assert np.all(ds.claim_date <= np.datetime64("2026-12-01"))

def test_sorted_by_claim_date(ds):
    assert np.all(np.diff(ds.claim_date) >= np.timedelta64(0, "D"))

def test_each_holder_has_one_product_and_sum_insured(ds):
    for col in (ds.product_code, ds.sum_insured):
        pairs = np.unique(np.stack([ds.holder_id, col.astype(np.float64)]), axis=1)
        assert pairs.shape[1] == len(np.unique(ds.holder_id))

# --- Planted fraud ---
def test_fraud_rate_close_to_target(ds):
    assert abs(ds.is_fraud.mean() - 0.03) < 0.005

def test_zero_fraud_rate():
    assert not small(rate=0.0, n=2_000).is_fraud.any()

def test_some_fraud_is_early(ds):
    days = (ds.claim_date - ds.policy_start) / np.timedelta64(1, "D")
    assert np.mean(days[ds.is_fraud] < 15) > 5 * np.mean(days[~ds.is_fraud] < 15)

def test_fraud_amounts_are_higher_on_average(ds):
    ratio = ds.amount / ds.sum_insured
    assert ratio[ds.is_fraud].mean() > 2 * ratio[~ds.is_fraud].mean()

# --- z-scores ---
def test_zscore_matches_loop_version():
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 1_000)
    np.testing.assert_allclose(zscore(x), zscore_loop(list(x)))

def test_zscore_has_mean_0_std_1():
    z = zscore(np.array([1.0, 2.0, 3.0, 4.0, 10.0]))
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12

def test_zscore_constant_input_gives_zeros():
    np.testing.assert_array_equal(zscore(np.full(5, 3.0)), np.zeros(5))

def test_zscore_by_group_matches_per_group_zscore():
    rng = np.random.default_rng(1)
    values = rng.normal(100, 20, 3_000)
    groups = rng.integers(0, 4, 3_000)
    out = zscore_by_group(values, groups)
    for g in range(4):
        np.testing.assert_allclose(out[groups == g], zscore(values[groups == g]))

def test_zscore_by_group_single_value_group_is_zero():
    out = zscore_by_group(np.array([5.0, 1.0, 2.0, 3.0]), np.array([0, 1, 1, 1]))
    assert out[0] == 0.0
