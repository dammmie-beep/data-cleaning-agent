"""
profiler.py — Analyse a DataFrame and return a structured issues report.

Issues detected
---------------
null          : missing / NaN values per column
type_mismatch : object columns whose dominant type is numeric or datetime
                but contain un-coercible values; also all-numeric object cols
outlier       : IQR-fence method  (Q1 - 1.5·IQR  /  Q3 + 1.5·IQR)
string_format : inconsistent patterns inside string columns —
                  • leading / trailing whitespace
                  • mixed case  (lower / Title / UPPER coexisting)
                  • mixed date-like formats  (YYYY-MM-DD vs DD/MM/YYYY vs …)
                  • mixed numeric-string formats  (1,234  vs  1234  vs  1.234)
                  • mixed boolean representations  (True/False vs yes/no vs 1/0)
duplicate     : fully-duplicated rows (reported at the DataFrame level)

Public API
----------
profile(df)           → ProfileReport
profile_to_dict(df)   → dict  (same data, no dataclass wrapper)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ColumnIssue:
    column: str
    issue_type: str   # "null" | "type_mismatch" | "outlier" | "string_format"
    severity: str     # "high" | "medium" | "low"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProfileReport:
    row_count: int
    column_count: int
    duplicate_row_count: int
    duplicate_row_pct: float
    column_issues: list[ColumnIssue] = field(default_factory=list)

    # ------------------------------------------------------------------ API

    def has_issues(self) -> bool:
        return bool(self.column_issues) or self.duplicate_row_count > 0

    def summary(self) -> str:
        lines = [
            f"Rows: {self.row_count}  Columns: {self.column_count}",
            f"Duplicate rows: {self.duplicate_row_count} "
            f"({self.duplicate_row_pct:.1f}%)",
        ]
        for iss in self.column_issues:
            lines.append(f"  [{iss.severity.upper():6}] [{iss.issue_type:14}] "
                         f"{iss.column}: {iss.details}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """
        Return a structured summary dict grouped by category.

        Schema
        ------
        {
          "shape": {"rows": int, "columns": int},
          "duplicates": {
            "count": int, "pct": float, "sample_indices": [int, ...]
          },
          "issues_by_column": {
            "<col>": [{"issue_type": ..., "severity": ..., ...details}, ...]
          },
          "issue_counts": {
            "null": int, "type_mismatch": int,
            "outlier": int, "string_format": int, "total": int
          },
          "columns_affected": int
        }
        """
        issues_by_col: dict[str, list[dict]] = {}
        counts: Counter = Counter()

        for iss in self.column_issues:
            entry = {"issue_type": iss.issue_type, "severity": iss.severity,
                     **iss.details}
            issues_by_col.setdefault(iss.column, []).append(entry)
            counts[iss.issue_type] += 1

        return {
            "shape": {"rows": self.row_count, "columns": self.column_count},
            "duplicates": {
                "count": self.duplicate_row_count,
                "pct": self.duplicate_row_pct,
            },
            "issues_by_column": issues_by_col,
            "issue_counts": {
                "null": counts["null"],
                "type_mismatch": counts["type_mismatch"],
                "outlier": counts["outlier"],
                "string_format": counts["string_format"],
                "total": sum(counts.values()),
            },
            "columns_affected": len(issues_by_col),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ---------------------------------------------------------------------------
# Internal detectors
# ---------------------------------------------------------------------------

def _detect_nulls(df: pd.DataFrame) -> list[ColumnIssue]:
    issues = []
    n = len(df)
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        if null_count == 0:
            continue
        pct = round(null_count / n * 100, 2)
        severity = "high" if pct >= 30 else "medium" if pct >= 5 else "low"
        issues.append(ColumnIssue(
            column=col,
            issue_type="null",
            severity=severity,
            details={"null_count": null_count, "null_pct": pct},
        ))
    return issues


def _detect_type_mismatches(df: pd.DataFrame) -> list[ColumnIssue]:
    """
    Inspect object-dtype columns for dominant-type violations.

    Cases
    -----
    A. All values coerce cleanly to numeric → column should be cast (stored wrong).
    B. ≥70 % coerce to numeric but some don't → mixed numeric/string.
    C. ≥70 % coerce to datetime but some don't → mixed datetime/string.
    """
    issues = []
    for col in df.select_dtypes(include="object").columns:
        series = df[col].dropna()
        if series.empty:
            continue

        # --- numeric ---
        numeric = pd.to_numeric(series, errors="coerce")
        bad_n = int(numeric.isna().sum())

        if bad_n == 0:
            issues.append(ColumnIssue(
                column=col,
                issue_type="type_mismatch",
                severity="medium",
                details={
                    "dominant_type": "numeric",
                    "bad_value_count": 0,
                    "note": "all values are numeric but column is stored as object",
                },
            ))
            continue

        num_ratio = 1 - bad_n / len(series)
        if num_ratio >= 0.7:
            samples = series[numeric.isna()].unique().tolist()[:10]
            issues.append(ColumnIssue(
                column=col,
                issue_type="type_mismatch",
                severity="high" if num_ratio >= 0.9 else "medium",
                details={
                    "dominant_type": "numeric",
                    "bad_value_count": bad_n,
                    "bad_value_pct": round(bad_n / len(series) * 100, 2),
                    "sample_bad_values": [str(v) for v in samples],
                },
            ))
            continue

        # --- datetime ---
        dt = pd.to_datetime(series, errors="coerce", format="mixed")
        bad_dt = int(dt.isna().sum())
        dt_ratio = 1 - bad_dt / len(series)
        if dt_ratio >= 0.7 and bad_dt > 0:
            samples = series[dt.isna()].unique().tolist()[:10]
            issues.append(ColumnIssue(
                column=col,
                issue_type="type_mismatch",
                severity="high" if dt_ratio >= 0.9 else "medium",
                details={
                    "dominant_type": "datetime",
                    "bad_value_count": bad_dt,
                    "bad_value_pct": round(bad_dt / len(series) * 100, 2),
                    "sample_bad_values": [str(v) for v in samples],
                },
            ))

    return issues


def _detect_outliers(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> list[ColumnIssue]:
    """
    IQR-fence outlier detection for every numeric column.

    Fences:  lower = Q1 − multiplier·IQR
             upper = Q3 + multiplier·IQR
    """
    issues = []
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if len(series) < 4:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if iqr == 0:
            continue  # constant column — no meaningful fence

        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        mask = (series < lower) | (series > upper)
        outlier_count = int(mask.sum())

        if outlier_count == 0:
            continue

        pct = round(outlier_count / len(series) * 100, 2)
        severity = "high" if pct >= 10 else "medium" if pct >= 3 else "low"
        issues.append(ColumnIssue(
            column=col,
            issue_type="outlier",
            severity=severity,
            details={
                "outlier_count": outlier_count,
                "outlier_pct": pct,
                "method": "IQR",
                "iqr_multiplier": iqr_multiplier,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower, 4),
                "upper_fence": round(upper, 4),
                "n_below_fence": int((series < lower).sum()),
                "n_above_fence": int((series > upper).sum()),
                "col_median": round(float(series.median()), 4),
            },
        ))
    return issues


# ---------------------------------------------------------------------------
# String-format detector
# ---------------------------------------------------------------------------

# Compiled patterns used to classify individual cell values
_DATE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("YYYY-MM-DD",   re.compile(r"^\d{4}-\d{2}-\d{2}$")),
    ("DD/MM/YYYY",   re.compile(r"^\d{2}/\d{2}/\d{4}$")),
    ("MM/DD/YYYY",   re.compile(r"^\d{2}/\d{2}/\d{4}$")),   # same regex, different label
    ("DD-MM-YYYY",   re.compile(r"^\d{2}-\d{2}-\d{4}$")),
    ("YYYY/MM/DD",   re.compile(r"^\d{4}/\d{2}/\d{2}$")),
    ("Mon DD YYYY",  re.compile(r"^[A-Za-z]{3}\s+\d{1,2}\s+\d{4}$")),
    ("DD Mon YYYY",  re.compile(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{4}$")),
]

_BOOL_GROUPS: list[frozenset[str]] = [
    frozenset({"true", "false"}),
    frozenset({"yes", "no"}),
    frozenset({"1", "0"}),
    frozenset({"y", "n"}),
    frozenset({"t", "f"}),
]

_NUMERIC_FORMAT_RE = re.compile(
    r"^[+-]?[\d,]+(\.\d+)?$|^[+-]?\d+(\,\d+)?$"
)


def _classify_case(value: str) -> str:
    if value != value.strip():
        return "whitespace"
    if value.islower():
        return "lower"
    if value.isupper():
        return "upper"
    if value.istitle():
        return "title"
    return "mixed"


def _classify_date_fmt(value: str) -> str | None:
    for label, pat in _DATE_PATTERNS:
        if pat.match(value):
            return label
    return None


def _classify_numeric_fmt(value: str) -> str | None:
    """Return 'comma_thousands', 'plain', or None."""
    if not _NUMERIC_FORMAT_RE.match(value):
        return None
    if "," in value:
        return "comma_thousands"
    return "plain"


def _classify_bool_fmt(value: str) -> str | None:
    low = value.strip().lower()
    for group in _BOOL_GROUPS:
        if low in group:
            return str(sorted(group))
    return None


def _detect_string_formats(df: pd.DataFrame, sample_limit: int = 500) -> list[ColumnIssue]:
    """
    Scan string (object) columns for intra-column format inconsistencies.

    Sub-checks per column
    ---------------------
    whitespace   : any cell has leading or trailing spaces
    case         : multiple case styles coexist (lower / Title / UPPER)
    date_format  : values look date-like but use different patterns
    numeric_fmt  : mix of comma-separated thousands vs plain integers/floats
    bool_repr    : boolean-like values from different representation groups
                   (e.g. "True" alongside "yes")
    """
    issues = []

    for col in df.select_dtypes(include="object").columns:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue

        # Use a deterministic sample for large columns to keep profiling fast
        if len(series) > sample_limit:
            series = series.sample(sample_limit, random_state=42)

        col_issues: list[dict] = []

        # 1. Whitespace
        ws_mask = series != series.str.strip()
        ws_count = int(ws_mask.sum())
        if ws_count:
            col_issues.append({
                "sub_type": "whitespace",
                "affected_count": ws_count,
                "affected_pct": round(ws_count / len(series) * 100, 2),
                "sample_values": series[ws_mask].unique().tolist()[:5],
            })

        clean = series.str.strip()

        # 2. Case inconsistency
        cases = clean.map(_classify_case)
        case_counts = cases.value_counts().to_dict()
        # Ignore "whitespace" entries (already reported) and "mixed"
        real_cases = {k: v for k, v in case_counts.items()
                      if k not in ("whitespace", "mixed") and v > 0}
        if len(real_cases) >= 2:
            col_issues.append({
                "sub_type": "mixed_case",
                "case_distribution": real_cases,
                "sample_lower": clean[cases == "lower"].unique().tolist()[:3],
                "sample_title": clean[cases == "title"].unique().tolist()[:3],
                "sample_upper": clean[cases == "upper"].unique().tolist()[:3],
            })

        # 3. Date-format inconsistency
        date_fmts = clean.map(_classify_date_fmt).dropna()
        if not date_fmts.empty:
            fmt_counts = date_fmts.value_counts().to_dict()
            if len(fmt_counts) >= 2:
                col_issues.append({
                    "sub_type": "mixed_date_format",
                    "format_distribution": fmt_counts,
                })

        # 4. Mixed numeric format
        num_fmts = clean.map(_classify_numeric_fmt).dropna()
        if not num_fmts.empty:
            nfmt_counts = num_fmts.value_counts().to_dict()
            if len(nfmt_counts) >= 2:
                col_issues.append({
                    "sub_type": "mixed_numeric_format",
                    "format_distribution": nfmt_counts,
                })

        # 5. Mixed boolean representations
        bool_fmts = clean.map(_classify_bool_fmt).dropna()
        if not bool_fmts.empty:
            bfmt_counts = bool_fmts.value_counts().to_dict()
            if len(bfmt_counts) >= 2:
                col_issues.append({
                    "sub_type": "mixed_bool_representation",
                    "format_distribution": bfmt_counts,
                })

        if col_issues:
            n_cells = sum(
                c.get("affected_count", 0) if "affected_count" in c
                else len(series)   # conservative for non-whitespace checks
                for c in col_issues
            )
            severity = "high" if len(col_issues) >= 3 else "medium" if len(col_issues) == 2 else "low"
            issues.append(ColumnIssue(
                column=col,
                issue_type="string_format",
                severity=severity,
                details={
                    "sub_issue_count": len(col_issues),
                    "sub_issues": col_issues,
                },
            ))

    return issues


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def profile(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    string_sample_limit: int = 500,
) -> ProfileReport:
    """
    Profile *df* and return a :class:`ProfileReport`.

    Parameters
    ----------
    df:
        The DataFrame to analyse.
    iqr_multiplier:
        Fence width for the IQR outlier method (default 1.5).
    string_sample_limit:
        Max rows sampled per column for string-format checks (default 500).
    """
    n = len(df)
    dup_count = int(df.duplicated().sum())

    issues: list[ColumnIssue] = []
    issues.extend(_detect_nulls(df))
    issues.extend(_detect_type_mismatches(df))
    issues.extend(_detect_outliers(df, iqr_multiplier=iqr_multiplier))
    issues.extend(_detect_string_formats(df, sample_limit=string_sample_limit))

    return ProfileReport(
        row_count=n,
        column_count=len(df.columns),
        duplicate_row_count=dup_count,
        duplicate_row_pct=round(dup_count / n * 100, 2) if n else 0.0,
        column_issues=issues,
    )


def profile_to_dict(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    string_sample_limit: int = 500,
) -> dict:
    """
    Convenience wrapper: profile *df* and return the structured dict directly.

    Equivalent to ``profile(df).to_dict()``.
    """
    return profile(
        df,
        iqr_multiplier=iqr_multiplier,
        string_sample_limit=string_sample_limit,
    ).to_dict()
