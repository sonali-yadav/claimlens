import numpy as np
import pandas as pd

from claimlens.data.generator import PRODUCTS, ClaimDataset

PRODUCT_NAMES = [p.value for p in PRODUCTS]           # ["motor", "health", "travel", "home"]
CLAIM_COLUMNS = ["claim_id", "holder_id", "claim_date", "amount", "is_fraud"]
POLICY_COLUMNS = ["holder_id", "product", "policy_start", "sum_insured"]


def load_frames(ds: ClaimDataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(ds.columns())
    codes = df["product_code"]
    df["product"] = pd.Categorical.from_codes(codes, categories=pd.Index(PRODUCT_NAMES))
    claims = df[[c for c in CLAIM_COLUMNS]].copy()
    policies = df[[p for p in POLICY_COLUMNS]].drop_duplicates(
        subset="holder_id").sort_values("holder_id").reset_index(drop=True)
    return claims, policies
