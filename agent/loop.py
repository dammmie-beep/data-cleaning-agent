"""
loop.py — Orchestrate the full data-cleaning pipeline.

Pipeline per iteration:
  1. profile(df)          → ProfileReport
  2. LLM(profile)         → Python fix code
  3. execute(fix_code)    → cleaned DataFrame
  4. validate(cleaned_df) → ValidationResult
  5. If validation fails AND retries remain → go to 2 with updated profile
  6. After max retries or success → return AgentResult

Every attempt is logged in AgentResult.attempts so the HTML report can render
a complete audit trail.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from agent.profiler import profile, ProfileReport
from agent.cleaner import execute_cleaning_code, CleanResult
from agent.validator import validate, ValidationResult

if TYPE_CHECKING:
    from llm.groq_client import GroqClient

logger = logging.getLogger(__name__)


@dataclass
class Attempt:
    attempt_number: int
    profile_report: ProfileReport
    generated_code: str
    clean_result: CleanResult
    validation_result: ValidationResult


@dataclass
class AgentResult:
    success: bool
    final_df: pd.DataFrame | None
    attempts: list[Attempt] = field(default_factory=list)
    message: str = ""

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)


def run_cleaning_loop(
    df: pd.DataFrame,
    llm_client: "GroqClient",
    max_retries: int = 3,
) -> AgentResult:
    """
    Run the profile → LLM → clean → validate loop.

    Parameters
    ----------
    df:
        Raw input DataFrame.
    llm_client:
        An initialised :class:`~llm.groq_client.GroqClient` instance.
    max_retries:
        Maximum number of fix attempts (default 3).

    Returns
    -------
    AgentResult
        Contains the cleaned DataFrame (or None on total failure) and the full
        audit trail of every attempt.
    """
    current_df = df.copy()
    attempts: list[Attempt] = []

    for attempt_num in range(1, max_retries + 1):
        logger.info("=== Attempt %d / %d ===", attempt_num, max_retries)

        # 1. Profile current state
        profile_report = profile(current_df)
        logger.info("Profile:\n%s", profile_report.summary())

        if not profile_report.has_issues():
            logger.info("No issues found — data is already clean.")
            # Still record a synthetic attempt so the report isn't empty
            attempts.append(Attempt(
                attempt_number=attempt_num,
                profile_report=profile_report,
                generated_code="# No issues found — no cleaning required.",
                clean_result=CleanResult(success=True, df=current_df, executed_code=""),
                validation_result=validate(current_df),
            ))
            return AgentResult(
                success=True,
                final_df=current_df,
                attempts=attempts,
                message="Data was already clean — no fixes needed.",
            )

        # 2. Ask LLM for fix code
        logger.info("Requesting fix code from LLM...")
        previous_errors: list[str] = (
            attempts[-1].validation_result.errors if attempts else []
        )
        generated_code = llm_client.generate_cleaning_code(
            profile_report=profile_report,
            df_sample=current_df.head(5),
            previous_errors=previous_errors,
        )
        logger.debug("Generated code:\n%s", generated_code)

        # 3. Execute the fix
        clean_result = execute_cleaning_code(current_df, generated_code)

        if not clean_result.success:
            logger.warning(
                "Code execution failed on attempt %d: %s",
                attempt_num,
                clean_result.error,
            )
            val_result = ValidationResult(
                passed=False,
                errors=[f"Code execution error: {clean_result.error}"],
            )
            attempts.append(Attempt(
                attempt_number=attempt_num,
                profile_report=profile_report,
                generated_code=generated_code,
                clean_result=clean_result,
                validation_result=val_result,
            ))
            continue  # Retry with the same df (execution didn't mutate it)

        # 4. Validate
        val_result = validate(clean_result.df)
        attempts.append(Attempt(
            attempt_number=attempt_num,
            profile_report=profile_report,
            generated_code=generated_code,
            clean_result=clean_result,
            validation_result=val_result,
        ))

        if val_result.passed:
            logger.info("Validation passed on attempt %d.", attempt_num)
            return AgentResult(
                success=True,
                final_df=clean_result.df,
                attempts=attempts,
                message=f"Cleaning succeeded on attempt {attempt_num}.",
            )

        # Validation failed — update current_df to the best attempt so far
        # (so the next profile reflects the partially-cleaned state)
        logger.warning(
            "Validation failed on attempt %d:\n%s",
            attempt_num,
            val_result.summary(),
        )
        current_df = clean_result.df  # Carry forward partial progress

    # Exhausted retries
    last_df = attempts[-1].clean_result.df if attempts else None
    return AgentResult(
        success=False,
        final_df=last_df,
        attempts=attempts,
        message=(
            f"Cleaning did not fully pass validation after {max_retries} attempts. "
            "Returning best available result."
        ),
    )
