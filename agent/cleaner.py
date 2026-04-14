"""
cleaner.py — Execute LLM-generated cleaning code safely against a DataFrame.

The LLM returns a Python code block that receives `df` (a pandas DataFrame)
and must return a cleaned DataFrame assigned back to `df`.  We execute it in
an isolated namespace and return the result together with an execution log.
"""

from __future__ import annotations

import io
import logging
import textwrap
import traceback
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CleanResult:
    success: bool
    df: pd.DataFrame | None
    error: str | None = None
    executed_code: str = ""


def _strip_code_fences(code: str) -> str:
    """Remove ```python ... ``` or ``` ... ``` fences if present."""
    lines = code.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise DataFrame column names in-place:
      - Replace non-breaking spaces (\\xa0) and zero-width spaces with a
        regular ASCII space.
      - Strip leading / trailing whitespace.

    Call this immediately after reading a file so the rest of the pipeline
    always works with clean, predictable column names.
    """
    df.columns = [
        col.replace("\xa0", " ").replace("\u200b", "").replace("\u00a0", " ").strip()
        for col in df.columns
    ]
    return df


def _check_column_names(code: str, df: pd.DataFrame) -> str | None:
    """
    Scan the generated code for df['...'] / df["..."] references that don't
    exist in *df*.  Returns an error message if bad names are found, else None.

    Only matches explicit bracket-indexing patterns so keyword-argument strings
    like errors='coerce' are never flagged.
    """
    import re
    valid = set(df.columns)
    # Match df['col'] and df["col"] — single column access only
    candidates = re.findall(r"""df\[['"]([^'"]+)['"]\]""", code)
    bad = [c for c in candidates if c not in valid]
    if bad:
        return (
            f"Generated code references column name(s) that do not exist in the "
            f"DataFrame: {bad}. "
            f"Valid columns: {sorted(valid)}"
        )
    return None


def execute_cleaning_code(df: pd.DataFrame, code: str) -> CleanResult:
    """
    Execute *code* against a copy of *df* and return a :class:`CleanResult`.

    The code string must:
      - Use the variable ``df`` to reference the input DataFrame.
      - Produce the cleaned result back in ``df``.

    A defensive copy of the original is kept so that a failed execution never
    mutates the caller's DataFrame.
    """
    clean_code = _strip_code_fences(code)
    clean_code = textwrap.dedent(clean_code)

    df_copy = df.copy()

    # pandas 3.x uses Arrow-backed StringDtype by default which rejects numeric
    # reductions (.mean(), .astype(float), etc.).  select_dtypes(include="string")
    # reliably catches all Arrow string variants; convert them to plain object so
    # LLM-generated code behaves identically to pandas 1/2.
    string_cols = df_copy.select_dtypes(include="string").columns.tolist()
    if string_cols:
        df_copy[string_cols] = df_copy[string_cols].astype(object)
        logger.debug("Converted %d Arrow-string column(s) to object: %s", len(string_cols), string_cols)

    # Pre-flight: catch hallucinated column names before exec
    col_error = _check_column_names(clean_code, df_copy)
    if col_error:
        logger.error("Column name pre-flight failed: %s", col_error)
        return CleanResult(success=False, df=None, error=col_error, executed_code=clean_code)

    import numpy as np  # make numpy available to exec'd code without an extra import
    namespace: dict = {"df": df_copy, "pd": pd, "np": np}

    # Capture stdout/stderr from exec
    log_buffer = io.StringIO()
    handler = logging.StreamHandler(log_buffer)
    handler.setLevel(logging.DEBUG)
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)

    try:
        exec(clean_code, namespace)  # noqa: S102
        result_df = namespace.get("df")

        if not isinstance(result_df, pd.DataFrame):
            raise TypeError(
                f"Cleaning code did not produce a DataFrame; got {type(result_df)}"
            )

        logger.info("Cleaning code executed successfully (%d rows).", len(result_df))
        return CleanResult(success=True, df=result_df, executed_code=clean_code)

    except Exception:  # noqa: BLE001
        error_msg = traceback.format_exc()
        logger.error("Cleaning code execution failed:\n%s", error_msg)
        return CleanResult(
            success=False,
            df=None,
            error=error_msg,
            executed_code=clean_code,
        )
    finally:
        root_logger.removeHandler(handler)
