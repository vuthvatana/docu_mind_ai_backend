"""Index the sample documents into an isolated store and run every case through the real pipeline."""

import hashlib
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from evaluation import judge
from evaluation.dataset import EvalCase, EvalDataset
from evaluation.metrics import (
    CaseResult,
    RetrievedPassage,
    evaluate_retrieval,
    fact_coverage,
    query_resolved,
)
from schemas.chat import ChatMessageOut
from services import app_settings, document_text, vector_store
from services.document_loader import FILE_TYPES
from services.document_registry import DocumentRecord, registry
from services.errors import NoDocumentsError
from services.ingestion_service import process_document
from services.rag_service import NOT_FOUND_MESSAGE, answer_question
from services.text_splitter import INDEX_VERSION

MAX_CONSECUTIVE_ERRORS = 3


def _remove(record: DocumentRecord) -> None:
    vector_store.delete_document(record.id)
    (settings.upload_dir / record.stored_filename).unlink(missing_ok=True)
    document_text.delete(record.id)
    registry.remove(record.id)


def index_documents(
    names: list[str], docs_dir: Path, reindex: bool = False, log: Callable[[str], None] = print
) -> None:
    """Make sure every sample document is indexed with the current chunk and embedding settings.

    Documents that are already indexed and unchanged are reused, so repeated runs
    do not spend embedding quota again. Raises SystemExit if indexing fails.
    """
    chunk = app_settings.get()
    settings.ensure_directories()

    # Vectors from different embedding models (or sizes) cannot be compared or mixed.
    embedding = (settings.active_embedding_model, settings.active_embedding_dimensions)
    records = registry.list()
    if any(
        (r.indexed_embedding_model, r.indexed_embedding_dimensions) != embedding for r in records
    ):
        log("  The embedding settings changed (or are unknown), so everything is indexed again")
        vector_store.reset()
        for record in records:
            _remove(record)

    for name in names:
        data = (docs_dir / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()

        existing = registry.find_by_filename(name)
        if existing is not None:
            up_to_date = (
                existing.status == "indexed"
                and existing.content_hash == digest
                and existing.indexed_chunk_size == chunk.chunk_size
                and existing.indexed_chunk_overlap == chunk.chunk_overlap
                and existing.index_version == INDEX_VERSION
            )
            if up_to_date and not reindex:
                log(f"  {name}: already indexed ({existing.chunk_count} passages), reusing")
                continue
            _remove(existing)

        document_id = uuid.uuid4().hex
        stored = f"{document_id}{Path(name).suffix.lower()}"
        (settings.upload_dir / stored).write_bytes(data)
        registry.add(
            DocumentRecord(
                id=document_id,
                filename=name,
                file_type=FILE_TYPES.get(Path(name).suffix.lower(), "txt"),
                size_bytes=len(data),
                status="processing",
                progress=0,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                content_hash=digest,
                stored_filename=stored,
            )
        )
        log(f"  {name}: indexing...")
        process_document(document_id)  # runs here instead of in a background task
        record = registry.get(document_id)
        if record is None or record.status != "indexed":
            reason = record.error if record else "unknown error"
            raise SystemExit(f"Indexing {name} failed: {reason}")
        log(f"  {name}: indexed ({record.chunk_count} passages)")


def _history_messages(case: EvalCase) -> list[ChatMessageOut]:
    """The scripted conversation in the form the app stores it."""
    messages: list[ChatMessageOut] = []
    for number, turn in enumerate(case.history):
        messages.append(
            ChatMessageOut(id=f"q{number}", role="user", content=turn.question, created_at="")
        )
        messages.append(
            ChatMessageOut(
                id=f"a{number}",
                role="assistant",
                content=turn.answer or NOT_FOUND_MESSAGE,
                answered=turn.answered,
                created_at="",
            )
        )
    return messages


def run_case(
    case: EvalCase, top_k: int | None, use_judge: bool, judge_model: str | None
) -> CaseResult:
    result = CaseResult(
        id=case.id, question=case.question, answerable=case.answerable, follow_up=case.is_follow_up
    )
    try:
        rag = answer_question(case.question, top_k, history=_history_messages(case))
    except NoDocumentsError as exc:
        result.error = str(exc)
        return result
    except Exception as exc:  # Gemini outages, quota, bad key ...
        result.error = str(exc) or exc.__class__.__name__
        return result

    result.answer = rag.answer
    result.answered = rag.answered
    result.cited = [s.index for s in rag.sources] if rag.answered else []
    result.retrieved = [
        RetrievedPassage(
            index=s.index, filename=s.chunk.filename, page=s.chunk.page, score=s.chunk.score, text=s.chunk.text
        )
        for s in rag.retrieved
    ]
    if case.is_follow_up:
        result.search_query = rag.search_query or case.question
        result.query_resolved = query_resolved(case, result.search_query)
    result.behaved_correctly = rag.answered == case.answerable

    if case.answerable:
        result.retrieval_hit, result.evidence_recall, result.reciprocal_rank = evaluate_retrieval(
            case, result.retrieved
        )
        if rag.answered:
            result.fact_coverage = fact_coverage(rag.answer, case.expected_facts)

    if use_judge:
        passages = [(p.index, p.text) for p in result.retrieved]
        try:
            # Follow-ups are searched as a rewritten question, which has its own exact check.
            if case.answerable and not case.is_follow_up:
                relevant = judge.judge_context_relevance(case.question, passages, judge_model)
                result.relevant_passages = relevant
                result.context_relevance = len(relevant) / len(passages)
            if rag.answered:
                result.faithfulness, result.unsupported_claims = judge.judge_faithfulness(
                    rag.answer, passages, judge_model
                )
        except Exception as exc:
            result.judge_error = str(exc) or exc.__class__.__name__
    return result


@dataclass
class RunOutcome:
    results: list[CaseResult]
    aborted: bool = False


def run_evaluation(
    dataset: EvalDataset,
    cases: list[EvalCase],
    top_k: int | None,
    use_judge: bool,
    judge_model: str | None = None,
    delay: float = 0.0,
    on_result: Callable[[int, int, CaseResult], None] | None = None,
) -> RunOutcome:
    """Run the cases in order. Stops early after several failures in a row (for example a bad key)."""
    results: list[CaseResult] = []
    consecutive_errors = 0
    for number, case in enumerate(cases, start=1):
        result = run_case(case, top_k, use_judge, judge_model)
        results.append(result)
        if on_result:
            on_result(number, len(cases), result)

        consecutive_errors = consecutive_errors + 1 if result.error else 0
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            return RunOutcome(results, aborted=True)
        if delay and number < len(cases):
            time.sleep(delay)
    return RunOutcome(results)
