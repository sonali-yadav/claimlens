from claimlens.data.generator import ClaimDatasetBuilder
from claimlens.pipeline.load import load_frames
from claimlens.pipeline.base import Pipeline
from claimlens.pipeline.stages import CleanClaims, EnrichWithPolicy, FeatureBuilder

claims, policies = load_frames(ClaimDatasetBuilder().seed(42).build())
p = Pipeline([CleanClaims(), EnrichWithPolicy(policies), FeatureBuilder()])
out = p.run(claims)
for e in p.log: print(e)
print(out.groupby("is_fraud")[["days_since_policy_start", "amount_to_sum_insured", "claims_last_30d"]].mean())