import numpy as np
import pandas as pd
import pytest
from claimlens.data.generator import ClaimDatasetBuilder
from claimlens.pipeline.base import Pipeline, PipelineStage
from claimlens.pipeline.load import load_frames
from claimlens.pipeline.stages import CleanClaims, EnrichWithPolicy, FeatureBuilder

@pytest.fixture(scope="module")
def frames():
    return load_frames(ClaimDatasetBuilder().policyholders(3_000).seed(7).build())

@pytest.fixture
def raw_claims():
    return pd.DataFrame({
        "claim_id":   [1, 2, 2, 3, 4],
        "holder_id":  [10, 10, 10, 20, 20],
        "claim_date": pd.to_datetime(["2025-01-01", "2025-01-20", "2025-01-20", "2025-02-01", "2025-02-05"]),
        "amount":     [100.0, 200.0, 200.0, np.nan, -5.0],
    })

@pytest.fixture
def mini():
    """5 clean claims with policy columns already joined, for exact feature checks."""
    return pd.DataFrame({
        "claim_id":     [1, 2, 3, 4, 5],
        "holder_id":    [10, 10, 10, 20, 20],
        "claim_date":   pd.to_datetime(["2025-01-01", "2025-01-20", "2025-02-10", "2025-01-05", "2025-01-06"]),
        "amount":       [100.0, 300.0, 200.0, 1000.0, 1000.0],
        "product":      pd.Categorical(["motor", "motor", "motor", "health", "health"]),
        "policy_start": pd.to_datetime(["2024-12-01"] * 3 + ["2025-01-01"] * 2),
        "sum_insured":  [1000.0] * 3 + [5000.0] * 2,
    })

# --- load_frames ---
def test_load_splits_into_claims_and_policies(frames):
    claims, policies = frames
    assert list(claims.columns) == ["claim_id", "holder_id", "claim_date", "amount", "is_fraud"]
    assert list(policies.columns) == ["holder_id", "product", "policy_start", "sum_insured"]

def test_policies_have_one_row_per_holder(frames):
    claims, policies = frames
    assert policies["holder_id"].is_unique
    assert set(policies["holder_id"]) == set(claims["holder_id"])

def test_load_dtypes(frames):
    claims, policies = frames
    assert pd.api.types.is_datetime64_any_dtype(claims["claim_date"])
    assert isinstance(policies["product"].dtype, pd.CategoricalDtype)
    assert set(policies["product"].cat.categories) == {"motor", "health", "travel", "home"}

# --- Template Method: PipelineStage ---
def test_stage_without_transform_cannot_be_created():
    class Broken(PipelineStage):
        pass
    with pytest.raises(TypeError):
        Broken()

def test_run_validates_before_transform():
    calls = []
    class Needy(PipelineStage):
        required_columns = ("x",)
        def transform(self, df):
            calls.append("transform")
            return df
    with pytest.raises(ValueError):
        Needy().run(pd.DataFrame({"y": [1]}))
    assert calls == []

def test_stage_name_is_class_name():
    class AddOne(PipelineStage):
        def transform(self, df):
            return df
    assert AddOne().name == "AddOne"

# --- Pipeline ---
def test_pipeline_runs_stages_in_order_and_logs():
    class AddA(PipelineStage):
        def transform(self, df):
            return df.assign(a=1)
    class AddBFromA(PipelineStage):
        required_columns = ("a",)
        def transform(self, df):
            return df.assign(b=df["a"] + 1)
    p = Pipeline([AddA(), AddBFromA()])
    out = p.run(pd.DataFrame({"x": [1, 2, 3]}))
    assert out["b"].tolist() == [2, 2, 2]
    assert [(e.stage, e.rows_in, e.rows_out) for e in p.log] == [("AddA", 3, 3), ("AddBFromA", 3, 3)]

# --- CleanClaims ---
def test_clean_removes_duplicates_missing_and_non_positive(raw_claims):
    out = CleanClaims().run(raw_claims)
    assert out["claim_id"].tolist() == [1, 2]

def test_clean_does_not_change_its_input(raw_claims):
    before = raw_claims.copy()
    CleanClaims().run(raw_claims)
    pd.testing.assert_frame_equal(raw_claims, before)

def test_clean_requires_columns():
    with pytest.raises(ValueError):
        CleanClaims().run(pd.DataFrame({"claim_id": [1]}))

# --- EnrichWithPolicy ---
def test_enrich_keeps_every_claim(frames):
    claims, policies = frames
    out = EnrichWithPolicy(policies).run(claims)
    assert len(out) == len(claims)
    assert {"product", "policy_start", "sum_insured"} <= set(out.columns)
    assert out["sum_insured"].notna().all()

def test_enrich_keeps_claim_with_unknown_holder():
    claims = pd.DataFrame({"claim_id": [1, 2], "holder_id": [10, 99]})
    policies = pd.DataFrame({"holder_id": [10], "sum_insured": [500.0]})
    out = EnrichWithPolicy(policies).run(claims)
    assert len(out) == 2 and pd.isna(out.loc[out["holder_id"] == 99, "sum_insured"]).all()

def test_enrich_rejects_duplicate_policies():
    claims = pd.DataFrame({"claim_id": [1], "holder_id": [10]})
    policies = pd.DataFrame({"holder_id": [10, 10], "sum_insured": [1.0, 2.0]})
    with pytest.raises(ValueError):
        EnrichWithPolicy(policies).run(claims)

# --- FeatureBuilder (exact values on a 5-row fixture) ---
def by_id(df):
    return df.set_index("claim_id")

def test_days_since_policy_start(mini):
    f = by_id(FeatureBuilder().run(mini))
    assert f.loc[1, "days_since_policy_start"] == 31
    assert f.loc[4, "days_since_policy_start"] == 4

def test_amount_to_sum_insured(mini):
    f = by_id(FeatureBuilder().run(mini))
    assert f.loc[2, "amount_to_sum_insured"] == pytest.approx(0.3)

def test_amount_zscore_by_product(mini):
    f = by_id(FeatureBuilder().run(mini))
    # motor amounts 100, 300, 200 -> mean 200, std (ddof=0) 81.65
    assert f.loc[2, "amount_zscore_by_product"] == pytest.approx(100 / np.std([100, 300, 200]))
    assert f.loc[3, "amount_zscore_by_product"] == pytest.approx(0.0)
    # health amounts are identical -> std 0 -> z-score 0, not NaN
    assert f.loc[4, "amount_zscore_by_product"] == 0.0

def test_claims_last_30d(mini):
    f = by_id(FeatureBuilder().run(mini))
    # holder 10: Jan 1 -> 1; Jan 20 -> 2 (Jan 1 is 19 days earlier); Feb 10 -> 2 (Jan 1 is 40 days earlier, dropped)
    assert [f.loc[i, "claims_last_30d"] for i in (1, 2, 3)] == [1, 2, 2]
    assert [f.loc[i, "claims_last_30d"] for i in (4, 5)] == [1, 2]

def test_features_sorted_by_date_and_rows_preserved(mini):
    f = FeatureBuilder().run(mini)
    assert len(f) == 5
    assert f["claim_date"].is_monotonic_increasing

# --- End to end ---
def test_full_pipeline_on_generated_data(frames):
    claims, policies = frames
    p = Pipeline([CleanClaims(), EnrichWithPolicy(policies), FeatureBuilder()])
    out = p.run(claims)
    assert len(out) == len(claims)
    feats = ["days_since_policy_start", "amount_to_sum_insured", "amount_zscore_by_product", "claims_last_30d"]
    assert out[feats].notna().all().all()
    assert (out["days_since_policy_start"] >= 0).all()
    assert (out["claims_last_30d"] >= 1).all()
    assert out.loc[out["is_fraud"], "claims_last_30d"].mean() > out.loc[~out["is_fraud"], "claims_last_30d"].mean()
    assert [e.stage for e in p.log] == ["CleanClaims", "EnrichWithPolicy", "FeatureBuilder"]
