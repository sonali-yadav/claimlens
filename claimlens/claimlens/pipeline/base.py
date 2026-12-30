from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


class PipelineStage(ABC):
    """Every stage runs the same fixed recipe: validate, then transform.
    Subclasses fill in transform() (required) and may list required_columns."""

    required_columns: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """The subclass's class name, e.g. "CleanClaims"."""
        return type(self).__name__

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """The template method: call self.validate(df), then return self.transform(df)."""
        self.validate(df)
        return self.transform(df)

    def validate(self, df: pd.DataFrame) -> None:
        """ValueError naming any column from required_columns that is not in df.columns."""
        missing_reqd_cols = []
        for col in self.required_columns:
            if col not in df.columns:
                missing_reqd_cols.append(col)
        if len(missing_reqd_cols) > 0:
            raise ValueError(f"One or more required columns are missing: {missing_reqd_cols}")

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Each subclass MUST write this. Return a NEW DataFrame; never change df."""


@dataclass(frozen=True)
class StageLog:
    stage: str
    rows_in: int
    rows_out: int
    seconds: float


class Pipeline:
    def __init__(self, stages: list[PipelineStage]):
        self.stages = list(stages)
        self.log: list[StageLog] = []

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reset self.log. For each stage: note time.perf_counter() and len(df),
        df = stage.run(df), append a StageLog. Return the final df."""
        for stage in self.stages:
            start_time = time.perf_counter()
            start_len = len(df)
            df = stage.run(df)
            self.log.append(StageLog(stage=stage.name, rows_in=start_len, rows_out=len(df),
                                     seconds=time.perf_counter() - start_time))  
        return df  
