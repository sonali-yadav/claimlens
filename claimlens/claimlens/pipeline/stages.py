import pandas as pd

from .base import PipelineStage


class CleanClaims(PipelineStage):
    required_columns = ("claim_id", "holder_id", "claim_date", "amount")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates(subset='claim_id')
        df = df.dropna(subset='amount')
        df = df[df['amount'] > 0]
        df = df.astype({"claim_id": "int64", "holder_id": "int64", "amount": "float64"})
        df['claim_date'] = pd.to_datetime(df["claim_date"])
        df = df.reset_index(drop=True)
        return df


class EnrichWithPolicy(PipelineStage):
    required_columns = ("holder_id",)

    def __init__(self, policies: pd.DataFrame):
        self.policies = policies

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.merge(self.policies, on='holder_id', how='left', validate='many_to_one')
    

class FeatureBuilder(PipelineStage):
    required_columns = ("claim_id", "holder_id", "claim_date", "amount",
                        "product", "policy_start", "sum_insured")

    def __init__(self, window_days: int = 30):
        self.window = f"{window_days}D"        # "30D" = a 30-day window, in Pandas' notation

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Loop 5. Add 4 columns, in 3 parts:
        A. with .assign(): days_since_policy_start  (.dt.days of claim_date - policy_start)
                           amount_to_sum_insured    (amount / sum_insured)
        B. amount_zscore_by_product: groupby("product", observed=True)["amount"]
           -> .transform("mean") and .transform("std", ddof=0)
           -> (amount - mean) / std, then .where(std > 0, 0.0)
        C. claims_last_30d:
           sort by ["holder_id", "claim_date", "claim_id"], reset_index(drop=True)
           counts = out.groupby("holder_id").rolling(self.window, on="claim_date")["claim_id"].count()
           out["claims_last_30d"] = counts.to_numpy().astype("int64")
        Finally sort by ["claim_date", "claim_id"] and reset_index(drop=True)."""
        df = df.assign(days_since_policy_start=(df['claim_date'] - df['policy_start']).dt.days,
                       amount_to_sum_insured=df['amount'] / df['sum_insured'])
        mean = df.groupby("product")['amount'].transform("mean")
        std = df.groupby("product")['amount'].transform("std", ddof=0)
        amount_zscore_by_product = (df["amount"] - mean) / std
        amount_zscore_by_product = amount_zscore_by_product.where(std > 0, 0.0)
        df = df.assign(amount_zscore_by_product=amount_zscore_by_product)
        df = df.sort_values(["holder_id", "claim_date", "claim_id"]).reset_index(drop=True)
        counts = df.groupby("holder_id").rolling(self.window, on="claim_date")["claim_id"].count()
        df = df.assign(claims_last_30d=counts.to_numpy().astype("int64"))
        df = df.sort_values(["claim_date", "claim_id"]).reset_index(drop=True)
        return df



        
