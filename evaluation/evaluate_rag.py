"""Run the RAG evaluation from the command line.

From the backend folder (with the virtual environment active):

    python -m evaluation.evaluate_rag                 # full run, uses Gemini
    python -m evaluation.evaluate_rag --no-judge      # skip the two Gemini-graded metrics
    python -m evaluation.evaluate_rag --case rw-stipend --case no-ceo

The evaluation uses its own storage folder, so it never touches your uploaded documents
or chat history.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DATA = BACKEND_DIR / "evaluation" / ".eval_data"
DEFAULT_OUTPUT = BACKEND_DIR / "evaluation" / "results" / "latest.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DocuMind AI's retrieval and answers.")
    parser.add_argument("--dataset", type=Path, help="dataset JSON (default: the bundled sample)")
    parser.add_argument("--docs-dir", type=Path, help="folder with the dataset's documents")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_EVAL_DATA, help="separate storage for the evaluation index")
    parser.add_argument("--top-k", type=int, help="passages retrieved per question (default: the app setting, 3)")
    parser.add_argument("--no-judge", action="store_true", help="skip the Gemini-graded metrics (context relevance, faithfulness)")
    parser.add_argument("--judge-model", help="Gemini model used for grading (default: GEMINI_MODEL)")
    parser.add_argument("--case", action="append", dest="cases", metavar="ID", help="run only this case id (repeatable)")
    parser.add_argument("--follow-ups", action="store_true", help="run only the follow-up cases")
    parser.add_argument("--reindex", action="store_true", help="re-embed the sample documents even if they are already indexed")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (helps with rate limits)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the JSON results")
    parser.add_argument("--fail-under", type=float, help="exit with code 1 if any score is below this value (0 to 1)")
    parser.add_argument("--no-rerank", action="store_true", help="skip the reranking step, to compare answers with and without it")
    parser.add_argument("--validate-only", action="store_true", help="only check that the dataset is valid, without calling Gemini")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.top_k is not None and not 1 <= args.top_k <= 10:
        raise SystemExit("--top-k must be between 1 and 10.")
    if args.fail_under is not None and not 0 <= args.fail_under <= 1:
        raise SystemExit("--fail-under must be between 0 and 1.")

    data_dir = args.data_dir.resolve()
    if data_dir == (BACKEND_DIR / "data").resolve():
        raise SystemExit(
            "Refusing to use backend/data: that is where your real documents live. "
            "Choose another --data-dir."
        )
    # The services read their storage location when they are first imported,
    # so it must be set before importing anything from them.
    os.environ["DATA_DIR"] = str(data_dir)
    if args.no_rerank:
        os.environ["RERANK"] = "false"
    sys.path.insert(0, str(BACKEND_DIR))

    from evaluation import report, runner  # noqa: E402
    from evaluation.dataset import DEFAULT_DATASET, DEFAULT_DOCS_DIR, load_dataset  # noqa: E402
    from evaluation.metrics import summarize  # noqa: E402
    from config import settings  # noqa: E402

    dataset_path = args.dataset or DEFAULT_DATASET
    docs_dir = args.docs_dir or (args.dataset.parent / "sample_docs" if args.dataset else DEFAULT_DOCS_DIR)
    dataset = load_dataset(dataset_path, docs_dir)

    cases = dataset.cases
    if args.cases:
        unknown = set(args.cases) - {c.id for c in cases}
        if unknown:
            raise SystemExit(f"Unknown case id(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in set(args.cases)]

    if args.follow_ups:
        cases = [c for c in cases if c.is_follow_up]
        if not cases:
            raise SystemExit("There are no follow-up cases to run.")

    answerable = sum(c.answerable for c in cases)
    follow_ups = sum(c.is_follow_up for c in cases)
    print(f"Dataset: {dataset.name} ({answerable} answerable, {len(cases) - answerable} unanswerable; {follow_ups} are follow-ups)")
    print(f"Reranking: {'on, ' + str(settings.rerank_candidates) + ' candidates' if settings.rerank else 'off'}")
    if args.validate_only:
        print("The dataset is valid.")
        return 0

    if not settings.gemini_configured:
        raise SystemExit(
            "GEMINI_API_KEY is not set. Add it to backend/.env (the evaluation calls the real Gemini API)."
        )

    logging.basicConfig(level=logging.WARNING)
    print(f"Evaluation storage: {data_dir}")
    print("Preparing documents:")
    runner.index_documents(dataset.documents, docs_dir, reindex=args.reindex)

    print("Running questions:")
    outcome = runner.run_evaluation(
        dataset,
        cases,
        top_k=args.top_k,
        use_judge=not args.no_judge,
        judge_model=args.judge_model,
        delay=args.delay,
        on_result=lambda n, total, r: print("  " + report.case_line(n, total, r), flush=True),
    )

    summary = summarize(outcome.results)
    print(report.format_report(summary, outcome.results, outcome.aborted, args.top_k))
    report.write_json(
        args.output,
        summary,
        outcome.results,
        {
            "dataset": dataset.name,
            "answer_model": settings.gemini_model,
            "judge_model": None if args.no_judge else (args.judge_model or settings.gemini_model),
            "embedding_model": settings.embedding_model,
            "top_k": args.top_k,
        },
    )
    print(f"\nFull results: {args.output}")

    if outcome.aborted:
        return 2
    if args.fail_under is not None:
        worst = report.lowest_metric(summary)
        if worst is not None and worst < args.fail_under:
            print(f"Lowest score {worst:.2f} is below --fail-under {args.fail_under}.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
