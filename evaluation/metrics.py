"""Metrics for the RAG evaluation. Everything here is plain Python with no network calls."""

from dataclasses import dataclass, field

from evaluation.dataset import EvalCase, normalize


@dataclass
class RetrievedPassage:
    index: int  # 1-based rank, the same number the model sees as [n]
    filename: str
    page: int | None
    score: float
    text: str


@dataclass
class CaseResult:
    id: str
    question: str
    answerable: bool
    follow_up: bool = False
    # Follow-up cases: the question that was searched, and whether it was understood.
    search_query: str | None = None
    query_resolved: bool | None = None
    answer: str = ""
    answered: bool | None = None  # False when the assistant refused
    retrieved: list[RetrievedPassage] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)

    # Retrieval relevance (answerable cases)
    retrieval_hit: bool | None = None
    evidence_recall: float | None = None
    reciprocal_rank: float | None = None
    # Context relevance (answerable cases, needs the judge)
    context_relevance: float | None = None
    relevant_passages: list[int] = field(default_factory=list)
    # Answer faithfulness (answered cases, needs the judge)
    faithfulness: float | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    # Answer correctness (answerable, answered cases)
    fact_coverage: float | None = None
    # Refusal behaviour (all cases): unanswerable -> refused, answerable -> answered
    behaved_correctly: bool | None = None

    error: str | None = None  # the pipeline failed (for example a Gemini outage)
    judge_error: str | None = None  # only the judge calls failed


def evaluate_retrieval(case: EvalCase, passages: list[RetrievedPassage]) -> tuple[bool, float, float]:
    """Return (hit, evidence_recall, reciprocal_rank) for an answerable case.

    A passage contains the evidence when it comes from the right file and includes
    the exact evidence phrase. `hit` means every evidence phrase was retrieved,
    `reciprocal_rank` is 1 / the rank of the first passage with any evidence (0 if none).
    """
    phrases = [normalize(p) for p in case.evidence]
    texts = [
        normalize(p.text) if p.filename == case.source else "" for p in passages
    ]
    found = [any(phrase in text for text in texts) for phrase in phrases]
    recall = sum(found) / len(phrases)

    rank = 0
    for position, text in enumerate(texts, start=1):
        if any(phrase in text for phrase in phrases):
            rank = position
            break
    return recall == 1.0, recall, (1 / rank if rank else 0.0)


def query_resolved(case: EvalCase, query: str) -> bool:
    """True if the searched question names everything it should, and nothing it should not."""
    text = normalize(query)

    def mentions(term: str) -> bool:
        return any(normalize(option) in text for option in term.split("|"))

    return all(map(mentions, case.query_includes)) and not any(map(mentions, case.query_excludes))


def fact_coverage(answer: str, facts: list[str]) -> float | None:
    """Share of the expected facts that appear in the answer (case-insensitive)."""
    if not facts:
        return None
    text = normalize(answer)
    return sum(normalize(fact) in text for fact in facts) / len(facts)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(results: list[CaseResult]) -> dict[str, dict[str, float | int | None]]:
    """Average each metric over the cases it applies to. Failed cases are left out.

    Follow-up cases have their own group, so a misunderstood follow-up does not look like
    a search problem and the other scores stay comparable between runs.
    """
    completed = [r for r in results if r.error is None]
    ok = [r for r in completed if not r.follow_up]
    follow_ups = [r for r in completed if r.follow_up]
    answerable = [r for r in ok if r.answerable]
    unanswerable = [r for r in ok if not r.answerable]

    def avg(values: list[float | None]) -> float | None:
        return _mean([v for v in values if v is not None])

    return {
        "retrieval_relevance": {
            "hit_rate": avg([float(r.retrieval_hit) for r in answerable if r.retrieval_hit is not None]),
            "mean_reciprocal_rank": avg([r.reciprocal_rank for r in answerable]),
            "evidence_recall": avg([r.evidence_recall for r in answerable]),
            "cases": len(answerable),
        },
        "context_relevance": {
            "precision": avg([r.context_relevance for r in answerable]),
            "cases": sum(r.context_relevance is not None for r in answerable),
        },
        "answer_faithfulness": {
            "score": avg([r.faithfulness for r in ok]),
            "cases": sum(r.faithfulness is not None for r in ok),
        },
        "answer_correctness": {
            "fact_coverage": avg([r.fact_coverage for r in answerable if r.answered]),
            "cases": sum(r.fact_coverage is not None for r in answerable),
        },
        "refusal": {
            "correct_refusal_rate": avg([float(r.answered is False) for r in unanswerable]),
            "false_refusal_rate": avg([float(r.answered is False) for r in answerable]),
            "unanswerable_cases": len(unanswerable),
            "answerable_cases": len(answerable),
        },
        "follow_ups": {
            "query_resolved_rate": avg([float(r.query_resolved) for r in follow_ups if r.query_resolved is not None]),
            "hit_rate": avg([float(r.retrieval_hit) for r in follow_ups if r.retrieval_hit is not None]),
            "behaved_correctly_rate": avg([float(r.behaved_correctly) for r in follow_ups if r.behaved_correctly is not None]),
            "fact_coverage": avg([r.fact_coverage for r in follow_ups]),
            "faithfulness": avg([r.faithfulness for r in follow_ups]),
            "cases": len(follow_ups),
        },
        "run": {
            "total_cases": len(results),
            "failed_cases": len(results) - len(completed),
            "judge_failures": sum(r.judge_error is not None for r in completed),
        },
    }
