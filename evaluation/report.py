"""Turn evaluation results into a console report and a JSON file."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation.metrics import CaseResult

PASS_MARK = 0.8


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:5.1f}%"


def case_line(number: int, total: int, r: CaseResult) -> str:
    if r.error:
        return f"[{number}/{total}] {r.id}: ERROR {r.error}"
    parts = ["answered" if r.answered else "refused"]
    if r.query_resolved is not None:
        parts.append("follow-up understood" if r.query_resolved else "follow-up MISUNDERSTOOD")
    if r.answerable:
        parts.append(f"evidence {'found' if r.retrieval_hit else 'MISSED'} in top-{len(r.retrieved)}")
    if r.faithfulness is not None:
        parts.append(f"faithful {_pct(r.faithfulness).strip()}")
    if r.judge_error:
        parts.append("judge failed")
    verdict = "ok" if r.behaved_correctly else "WRONG"
    return f"[{number}/{total}] {r.id}: {verdict} ({', '.join(parts)})"


def metric_rows(summary: dict) -> list[tuple[str, str, float | None, str]]:
    """(group, name, value, explanation) rows for the table."""
    rv, cx, fa, co, rf, fu = (
        summary["retrieval_relevance"],
        summary["context_relevance"],
        summary["answer_faithfulness"],
        summary["answer_correctness"],
        summary["refusal"],
        summary["follow_ups"],
    )
    return [
        ("Retrieval relevance", "Hit rate", rv["hit_rate"], "right passage was in the top-k"),
        ("", "Mean reciprocal rank", rv["mean_reciprocal_rank"], "1.0 = right passage ranked first"),
        ("Context relevance", "Precision", cx["precision"], "passages that help answer (about 1/k if one passage holds the answer)"),
        ("Answer faithfulness", "Supported claims", fa["score"], "answer claims backed by the passages"),
        ("Answer correctness", "Expected facts", co["fact_coverage"], "key facts present in the answer"),
        ("Correct refusal", "Refused when missing", rf["correct_refusal_rate"], "unanswerable -> refused"),
        ("", "False refusals", rf["false_refusal_rate"], "answerable -> refused (lower is better)"),
        ("Follow-up questions", "Understood", fu["query_resolved_rate"], "rewritten question names the right topic"),
        ("", "Hit rate", fu["hit_rate"], "right passage was in the top-k"),
        ("", "Answered or refused", fu["behaved_correctly_rate"], "answered when covered, refused when not"),
        ("", "Expected facts", fu["fact_coverage"], "key facts present in the answer"),
        ("", "Supported claims", fu["faithfulness"], "answer claims backed by the passages"),
    ]


def format_report(summary: dict, results: list[CaseResult], aborted: bool, top_k: int | None) -> str:
    lines = ["", "=" * 72, "DocuMind AI evaluation results", "=" * 72]
    for group, name, value, note in metric_rows(summary):
        shown = "n/a" if value is None else (f"{value:.2f}" if name == "Mean reciprocal rank" else _pct(value).strip())
        lines.append(f"{group:<22}{name:<24}{shown:>8}   {note}")
    run = summary["run"]
    lines.append("-" * 72)
    lines.append(
        f"Cases: {run['total_cases']} run, {run['failed_cases']} failed, "
        f"{run['judge_failures']} with judge errors. Passages per question: {top_k or 'default'}."
    )
    if aborted:
        lines.append("Stopped early after repeated errors. Fix the problem above and run again.")

    problems = [r for r in results if r.error is None and not _case_ok(r)]
    if problems:
        lines += ["", "Cases that need a look:"]
        for r in problems:
            lines.append(f"  - {r.id}: {r.question}")
            if r.follow_up:
                verdict = "" if r.query_resolved else " (not what was meant)"
                lines.append(f"      searched for: {r.search_query!r}{verdict}")
            if r.answerable and r.answered is False:
                lines.append("      refused, but the documents contain the answer")
            if not r.answerable and r.answered:
                lines.append(f"      answered a question the documents do not cover: {r.answer[:140]!r}")
            if r.answerable and r.retrieval_hit is False:
                lines.append("      the passage with the answer was not retrieved")
            if r.answerable and r.answered and r.fact_coverage is not None and r.fact_coverage < 1:
                lines.append(f"      answer is missing expected facts: {r.answer[:140]!r}")
            for claim in r.unsupported_claims:
                lines.append(f"      unsupported claim: {claim}")
    failures = [r for r in results if r.error]
    if failures:
        lines += ["", "Cases that could not run:"]
        lines += [f"  - {r.id}: {r.error}" for r in failures]
    return "\n".join(lines)


def _case_ok(r: CaseResult) -> bool:
    return bool(
        r.behaved_correctly
        and (r.query_resolved is not False)
        and (r.retrieval_hit is not False)
        and (r.fact_coverage is None or r.fact_coverage >= 1)
        and (r.faithfulness is None or r.faithfulness >= 1)
    )


def lowest_metric(summary: dict) -> float | None:
    """The worst of the higher-is-better scores, used for --fail-under.

Context precision is left out: when a single passage holds the answer it cannot
exceed 1/k, so it is a diagnostic rather than a pass/fail score.
"""
    rf, fu = summary["refusal"], summary["follow_ups"]
    values = [
        summary["retrieval_relevance"]["hit_rate"],
        summary["answer_faithfulness"]["score"],
        summary["answer_correctness"]["fact_coverage"],
        rf["correct_refusal_rate"],
        None if rf["false_refusal_rate"] is None else 1 - rf["false_refusal_rate"],
        fu["query_resolved_rate"],
        fu["hit_rate"],
        fu["behaved_correctly_rate"],
        fu["fact_coverage"],
        fu["faithfulness"],
    ]
    present = [v for v in values if v is not None]
    return min(present) if present else None


def write_json(path: Path, summary: dict, results: list[CaseResult], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **meta,
        "summary": summary,
        "cases": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
