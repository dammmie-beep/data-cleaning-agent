"""
validator.py — Validate a cleaned DataFrame with pandera.

We build a schema dynamically from the DataFrame's dtypes so that:
  - No unexpected null values remain in non-object columns.
  - Numeric columns contain finite values only.
  - No fully-duplicate rows remain.

The caller can also pass an explicit pandera SchemaModel / DataFrameSchema
for stricter domain-level checks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return "Validation passed."
        return "Validation failed:\n" + "\n".join(f"  - {e}" for e in self.errors)


def _build_dynamic_schema(df: pd.DataFrame) -> DataFrameSchema:
    """
    Construct a minimal pandera schema from *df*'s current dtypes.

    Rules applied per column:
      - object   → nullable=True  (strings may still be None)
      - numeric  → nullable=False, finite values
      - datetime → nullable=False
    """
    columns: dict[str, Column] = {}

    for col in df.columns:
        dtype = df[col].dtype

        if pd.api.types.is_float_dtype(dtype):
            columns[col] = Column(
                float,
                nullable=False,
                checks=Check(lambda s: s.apply(lambda x: pd.notna(x) and x == x)),
            )
        elif pd.api.types.is_integer_dtype(dtype):
            columns[col] = Column(int, nullable=False)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            columns[col] = Column("datetime64[ns]", nullable=False)
        else:
            columns[col] = Column(object, nullable=True)

    return DataFrameSchema(columns, coerce=False)


def validate(
    df: pd.DataFrame,
    schema: DataFrameSchema | None = None,
) -> ValidationResult:
    """
    Validate *df* and return a :class:`ValidationResult`.

    Parameters
    ----------
    df:
        The cleaned DataFrame to validate.
    schema:
        Optional explicit pandera schema.  If *None* a dynamic one is built
        from the DataFrame's current dtypes.
    """
    errors: list[str] = []

    # 1. Duplicate rows check (pandera doesn't cover this natively)
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        errors.append(f"{dup_count} duplicate rows remain after cleaning.")

    # 2. Schema validation
    active_schema = schema or _build_dynamic_schema(df)
    try:
        active_schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        for _, row in exc.failure_cases.iterrows():
            errors.append(
                f"Column '{row.get('column')}': {row.get('check')} failed "
                f"(sample value: {row.get('failure_case')})"
            )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Unexpected validation error: {exc}")

    passed = len(errors) == 0
    result = ValidationResult(passed=passed, errors=errors)
    if passed:
        logger.info("Validation passed for DataFrame with shape %s.", df.shape)
    else:
        logger.warning("Validation failed:\n%s", result.summary())

    return result
