"""Load and validate the evaluation dataset."""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVALUATION_DIR / "sample_dataset.json"
DEFAULT_DOCS_DIR = EVALUATION_DIR / "sample_docs"


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so phrases match across line breaks."""
    return re.sub(r"\s+", " ", text).strip().lower()


class HistoryTurn(BaseModel):
    """One earlier question and answer, written in the dataset so every run is the same."""

    question: str = Field(min_length=1)
    answer: str = ""
    answered: bool = True  # False when the assistant had refused

    @model_validator(mode="after")
    def _check_answer(self) -> "HistoryTurn":
        if self.answered and not self.answer:
            raise ValueError("a history turn needs an 'answer' (or \"answered\": false).")
        return self


class EvalCase(BaseModel):
    id: str
    question: str = Field(min_length=3)
    answerable: bool
    # Answerable cases only: where the answer lives, and exact phrases that mark it.
    source: str | None = None
    evidence: list[str] = Field(default_factory=list)
    # Words or numbers the correct answer should contain (checked case-insensitively).
    expected_facts: list[str] = Field(default_factory=list)
    # Follow-up cases only: the conversation so far, and what the rewritten question must
    # and must not mention. "a|b" means either word is fine.
    history: list[HistoryTurn] = Field(default_factory=list)
    query_includes: list[str] = Field(default_factory=list)
    query_excludes: list[str] = Field(default_factory=list)
    note: str | None = None

    @property
    def is_follow_up(self) -> bool:
        return bool(self.history)

    @model_validator(mode="after")
    def _check_fields(self) -> "EvalCase":
        if self.answerable and (not self.source or not self.evidence):
            raise ValueError(f"case '{self.id}' is answerable, so it needs 'source' and 'evidence'.")
        if self.history and not self.query_includes:
            raise ValueError(f"case '{self.id}' has a history, so it needs 'query_includes'.")
        if not self.history and (self.query_includes or self.query_excludes):
            raise ValueError(f"case '{self.id}' checks the rewritten question but has no 'history'.")
        return self


class EvalDataset(BaseModel):
    name: str = "evaluation dataset"
    description: str = ""
    documents: list[str]
    cases: list[EvalCase]

    @model_validator(mode="after")
    def _check_unique(self) -> "EvalDataset":
        ids = [case.id for case in self.cases]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate case ids: {', '.join(sorted(duplicates))}")
        if not self.cases:
            raise ValueError("the dataset has no cases.")
        return self


def load_dataset(path: Path, docs_dir: Path) -> EvalDataset:
    """Read the dataset and make sure every document and evidence phrase really exists.

    A typo in an evidence phrase would otherwise look like a retrieval failure.
    """
    try:
        dataset = EvalDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise SystemExit(f"Dataset not found: {path}") from None
    except (json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"Dataset {path} is not valid:\n{exc}") from None

    texts: dict[str, str] = {}
    for name in dataset.documents:
        file = docs_dir / name
        if not file.is_file():
            raise SystemExit(f"Document listed in the dataset is missing: {file}")
        texts[name] = normalize(file.read_text(encoding="utf-8"))

    for case in dataset.cases:
        if not case.answerable:
            continue
        if case.source not in texts:
            raise SystemExit(f"Case '{case.id}' uses source '{case.source}', which is not in 'documents'.")
        for phrase in case.evidence:
            if normalize(phrase) not in texts[case.source]:
                raise SystemExit(
                    f"Case '{case.id}': the evidence phrase {phrase!r} does not appear in {case.source}."
                )
    return dataset
