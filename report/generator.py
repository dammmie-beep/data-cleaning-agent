"""
generator.py — Produce an HTML audit report from an AgentResult.

The report includes:
  - Summary table (input vs output shape, success/failure)
  - Per-attempt sections: profile issues, generated code, validation results
  - Inline CSS for a clean, readable layout (no external dependencies)
"""

from __future__ import annotations

import html
import textwrap
from collections import defaultdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.loop import AgentResult, Attempt

_CSS = """
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         margin: 0; padding: 24px; background: #f5f7fa; color: #24292e; }
  h1   { color: #0366d6; }
  h2   { color: #0366d6; border-bottom: 2px solid #e1e4e8; padding-bottom: 6px; }
  h3   { color: #586069; }
  .card { background: #fff; border: 1px solid #e1e4e8; border-radius: 8px;
          padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 12px;
           font-size: 12px; font-weight: 600; }
  .pass { background: #dcffe4; color: #22863a; }
  .fail { background: #ffdce0; color: #cb2431; }
  table { border-collapse: collapse; width: 100%; font-size: 14px; }
  th    { background: #f1f8ff; text-align: left; padding: 8px 12px;
          border: 1px solid #c8e1ff; }
  td    { padding: 7px 12px; border: 1px solid #e1e4e8; vertical-align: top; }
  tr:nth-child(even) td { background: #f6f8fa; }
  pre   { background: #1b1f23; color: #e1e4e8; padding: 16px; border-radius: 6px;
          overflow-x: auto; font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
  .meta { color: #586069; font-size: 13px; }
  .error-list li { color: #cb2431; }
</style>
"""


def _badge(passed: bool) -> str:
    cls = "pass" if passed else "fail"
    label = "PASSED" if passed else "FAILED"
    return f'<span class="badge {cls}">{label}</span>'


def _esc(text: str) -> str:
    return html.escape(str(text))


def _render_profile_table(issues: list) -> str:
    if not issues:
        return "<p>No issues detected.</p>"
    rows = ""
    for issue in issues:
        details_html = "<br>".join(
            f"<b>{_esc(k)}:</b> {_esc(str(v))}"
            for k, v in issue["details"].items()
        )
        rows += (
            f"<tr><td>{_esc(issue['column'])}</td>"
            f"<td>{_esc(issue['issue_type'])}</td>"
            f"<td>{details_html}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Column</th><th>Issue type</th><th>Details</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _render_attempt(attempt) -> str:
    pr = attempt.profile_report
    cr = attempt.clean_result
    vr = attempt.validation_result

    profile_dict = pr.to_dict()
    issues_html = _render_profile_table(profile_dict.get("column_issues", []))

    val_badge = _badge(vr.passed)
    errors_html = ""
    if vr.errors:
        items = "".join(f"<li>{_esc(e)}</li>" for e in vr.errors)
        errors_html = f'<ul class="error-list">{items}</ul>'

    exec_status = _badge(cr.success)
    exec_error = (
        f"<pre>{_esc(cr.error)}</pre>" if cr.error else ""
    )

    code_html = f"<pre>{_esc(cr.executed_code or attempt.generated_code)}</pre>"

    return f"""
<div class="card">
  <h3>Attempt {attempt.attempt_number}</h3>
  <p class="meta">
    Rows: {pr.row_count} | Columns: {pr.column_count} |
    Duplicate rows: {pr.duplicate_row_count}
  </p>

  <h4>Profile Issues</h4>
  {issues_html}

  <h4>Generated Cleaning Code</h4>
  {code_html}

  <h4>Execution {exec_status}</h4>
  {exec_error}

  <h4>Validation {val_badge}</h4>
  {errors_html if errors_html else "<p>All checks passed.</p>"}
</div>
"""


def _describe_issue(issue_type: str, details: dict) -> str:
    """Translate a raw issue dict into a plain-English sentence."""
    if issue_type == "null":
        return (
            f"{details.get('null_count', '?')} missing value(s) "
            f"({details.get('null_pct', '?')}% of rows)"
        )
    if issue_type == "type_mismatch":
        dom = details.get("dominant_type", "unknown")
        n = details.get("bad_value_count", 0)
        note = details.get("note", "")
        if n == 0:
            return f"stored as text but all values are {dom} — needs type cast"
        samples = details.get("sample_bad_values", [])
        sample_str = f"; e.g. {samples[:3]}" if samples else ""
        return (
            f"{n} value(s) cannot be parsed as {dom}{sample_str}"
        )
    if issue_type == "outlier":
        return (
            f"{details.get('outlier_count', '?')} outlier(s) "
            f"({details.get('outlier_pct', '?')}% of rows) — "
            f"IQR fences [{details.get('lower_fence', '?')}, {details.get('upper_fence', '?')}]"
        )
    if issue_type == "string_format":
        sub_issues = details.get("sub_issues", [])
        return "; ".join(s.get("sub_type", "?") for s in sub_issues)
    return str(details)


def _describe_action(issue_type: str, details: dict) -> str:
    """Return a plain-English description of the cleaning action for an issue."""
    if issue_type == "null":
        pct = details.get("null_pct", 0)
        if pct >= 30:
            return "Dropped rows with missing values (≥30% null)"
        return "Filled missing values with column median (numeric) or mode (text)"
    if issue_type == "type_mismatch":
        dom = details.get("dominant_type", "unknown")
        n = details.get("bad_value_count", 0)
        if n == 0:
            return f"Cast column to {dom} type"
        return (
            f"Stripped non-numeric characters, coerced to {dom} with "
            f"pd.to_numeric(errors='coerce'), then filled remaining NaN"
        )
    if issue_type == "outlier":
        return (
            f"Clipped outliers to IQR fences "
            f"[{details.get('lower_fence', '?')}, {details.get('upper_fence', '?')}]"
        )
    if issue_type == "string_format":
        sub_issues = details.get("sub_issues", [])
        actions = []
        for s in sub_issues:
            st = s.get("sub_type", "")
            if st == "whitespace":
                actions.append("stripped leading/trailing whitespace")
            elif st == "mixed_case":
                actions.append("standardised to consistent case")
            elif st == "mixed_date_format":
                actions.append("normalised date format to ISO 8601")
            elif st == "mixed_numeric_format":
                actions.append("removed thousands separators")
            elif st == "mixed_bool_representation":
                actions.append("unified boolean representation")
            else:
                actions.append(st)
        return "String format fixes: " + "; ".join(actions) if actions else "Normalised string format"
    return "Applied correction"



def generate_text_report(
    result: "AgentResult",
    original_df_shape: tuple[int, int] | None = None,
) -> str:
    """
    Build a human-readable plain-text report that describes:
      1. Every quality issue found in the original data.
      2. What cleaning action was taken for each issue.
      3. Whether validation passed after cleaning.
      4. A before/after comparison.

    Parameters
    ----------
    result:
        The :class:`~agent.loop.AgentResult` from the cleaning loop.
    original_df_shape:
        ``(rows, cols)`` of the original DataFrame.  Inferred from the first
        attempt's profile if omitted.
    """
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    W = 72  # line width for the report

    def rule(char="─"):
        return char * W

    def section(title: str) -> str:
        return f"\n{rule()}\n  {title}\n{rule()}\n"

    lines: list[str] = []

    # ── Header ─────────────────────────────────────────────────────────────
    lines += [
        rule("═"),
        "  DATA CLEANING AGENT — QUALITY REPORT",
        f"  Generated: {now}",
        rule("═"),
    ]

    # ── Summary ─────────────────────────────────────────────────────────────
    if original_df_shape is None and result.attempts:
        pr0 = result.attempts[0].profile_report
        original_df_shape = (pr0.row_count, pr0.column_count)

    orig_str = (f"{original_df_shape[0]} rows × {original_df_shape[1]} cols"
                if original_df_shape else "unknown")
    final_str = (f"{result.final_df.shape[0]} rows × {result.final_df.shape[1]} cols"
                 if result.final_df is not None else "N/A")
    status = "SUCCESS" if result.success else "PARTIAL (see validation errors)"

    lines += [
        section("SUMMARY"),
        f"  Status        : {status}",
        f"  Attempts used : {result.attempt_count}",
        f"  Input shape   : {orig_str}",
        f"  Output shape  : {final_str}",
        f"  Message       : {result.message}",
    ]

    if not result.attempts:
        lines.append("\n  No attempts recorded.")
        return "\n".join(lines) + "\n"

    # ── Issues found (from the first profile) ───────────────────────────────
    first_attempt = result.attempts[0]
    profile = first_attempt.profile_report
    profile_dict = profile.to_dict()
    issues_by_col = profile_dict.get("issues_by_column", {})
    counts = profile_dict.get("issue_counts", {})
    dups = profile_dict.get("duplicates", {})

    lines += [
        section("ISSUES FOUND IN ORIGINAL DATA"),
        f"  Rows             : {profile.row_count:,}",
        f"  Columns          : {profile.column_count}",
        f"  Duplicate rows   : {dups.get('count', 0):,} ({dups.get('pct', 0):.1f}%)",
        f"  Columns affected : {profile_dict.get('columns_affected', 0)}",
        f"  Total issues     : {counts.get('total', 0)} "
        f"(null={counts.get('null',0)}, type_mismatch={counts.get('type_mismatch',0)}, "
        f"outlier={counts.get('outlier',0)}, string_format={counts.get('string_format',0)})",
        "",
    ]

    if dups.get("count", 0):
        lines.append(f"  [DUPLICATE]  {dups['count']} fully-duplicate rows")

    if issues_by_col:
        for col, col_issues in issues_by_col.items():
            for iss in col_issues:
                severity = iss.get("severity", "?").upper()
                itype = iss.get("issue_type", "?")
                desc = _describe_issue(itype, iss)
                lines.append(f"  [{severity:<6}] [{itype:<14}] {col}: {desc}")
    else:
        lines.append("  No column-level issues detected.")

    # ── Cleaning actions ────────────────────────────────────────────────────
    lines += [section("CLEANING ACTIONS TAKEN")]

    if dups.get("count", 0):
        lines.append(f"  • Removed {dups['count']} duplicate rows (df.drop_duplicates)")

    if issues_by_col:
        for col, col_issues in issues_by_col.items():
            for iss in col_issues:
                itype = iss.get("issue_type", "?")
                action = _describe_action(itype, iss)
                lines.append(f"  • [{col}]  {action}")
    else:
        lines.append("  No cleaning actions required.")

    # ── Per-attempt log ─────────────────────────────────────────────────────
    lines += [section("ATTEMPT LOG")]

    for attempt in result.attempts:
        vr = attempt.validation_result
        cr = attempt.clean_result
        status_str = "PASSED" if vr.passed else "FAILED"
        exec_str   = "OK"     if cr.success  else "ERROR"
        lines += [
            f"  Attempt {attempt.attempt_number}  Execution: {exec_str}  Validation: {status_str}",
        ]
        if cr.error:
            for err_line in cr.error.strip().splitlines()[-5:]:
                lines.append(f"    Exec error  : {err_line}")
        if not vr.passed:
            for err in vr.errors:
                wrapped = textwrap.fill(err, width=W - 22, subsequent_indent=" " * 22)
                lines.append(f"    Validation  : {wrapped}")
        lines.append("")

    # ── Final validation ────────────────────────────────────────────────────
    last = result.attempts[-1]
    lines += [section("FINAL VALIDATION")]
    if last.validation_result.passed:
        lines.append("  All checks passed. Data is clean and ready to use.")
    else:
        lines.append("  Validation did not fully pass. Remaining issues:")
        for err in last.validation_result.errors:
            lines.append(f"    - {err}")

    # ── Before / after diff ─────────────────────────────────────────────────
    if original_df_shape and result.final_df is not None:
        rows_removed = original_df_shape[0] - result.final_df.shape[0]
        lines += [
            section("BEFORE / AFTER"),
            f"  {'':20} {'BEFORE':>10}   {'AFTER':>10}",
            f"  {'Rows':20} {original_df_shape[0]:>10,}   {result.final_df.shape[0]:>10,}",
            f"  {'Columns':20} {original_df_shape[1]:>10}   {result.final_df.shape[1]:>10}",
            f"  {'Rows removed':20} {rows_removed:>10,}",
        ]

    lines += ["", rule("═"), "  END OF REPORT", rule("═")]
    return "\n".join(lines) + "\n"


def generate_html_report(
    result: "AgentResult",
    original_df_shape: tuple[int, int] | None = None,
) -> str:
    """
    Build and return a full HTML report string from *result*.

    Parameters
    ----------
    result:
        The :class:`~agent.loop.AgentResult` from the cleaning loop.
    original_df_shape:
        ``(rows, cols)`` of the input DataFrame before cleaning, used in the
        summary section.  If omitted it is inferred from the first attempt's
        profile.
    """
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    overall_badge = _badge(result.success)

    if original_df_shape is None and result.attempts:
        pr = result.attempts[0].profile_report
        original_df_shape = (pr.row_count, pr.column_count)

    final_shape = (
        f"{result.final_df.shape[0]} × {result.final_df.shape[1]}"
        if result.final_df is not None
        else "N/A"
    )
    orig_shape_str = (
        f"{original_df_shape[0]} × {original_df_shape[1]}"
        if original_df_shape
        else "N/A"
    )

    summary_rows = f"""
    <tr><td>Status</td><td>{overall_badge}</td></tr>
    <tr><td>Attempts</td><td>{result.attempt_count} / {result.attempt_count}</td></tr>
    <tr><td>Input shape</td><td>{orig_shape_str}</td></tr>
    <tr><td>Output shape</td><td>{final_shape}</td></tr>
    <tr><td>Message</td><td>{_esc(result.message)}</td></tr>
    """

    attempts_html = "\n".join(_render_attempt(a) for a in result.attempts)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Data Cleaning Agent — Audit Report</title>
  {_CSS}
</head>
<body>
  <h1>Data Cleaning Agent — Audit Report</h1>
  <p class="meta">Generated: {now}</p>

  <div class="card">
    <h2>Summary</h2>
    <table>
      <thead><tr><th>Field</th><th>Value</th></tr></thead>
      <tbody>{summary_rows}</tbody>
    </table>
  </div>

  <h2>Attempt Details</h2>
  {attempts_html if attempts_html else "<p>No attempts recorded.</p>"}
</body>
</html>
"""
