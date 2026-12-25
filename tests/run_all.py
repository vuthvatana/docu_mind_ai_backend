"""Run every backend test and print a summary.

    python tests/run_all.py

The tests use stand-ins for Gemini, so they need no API key and no internet.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_TESTS = HERE.parent / "agents" / "tests"
TESTS = [HERE / name for name in (
    "test_documents.py", "test_chat.py", "test_history_settings.py", "test_evaluation.py", "test_regressions.py",
    "test_reliability.py", "test_search_and_files.py", "test_streaming_and_tools.py", "test_accounts.py", "test_admin.py", "test_backup.py", "test_sharing.py", "test_chat_search.py", "test_export.py", "test_rerank.py", "test_folders.py", "test_dashboard.py", "test_limits.py",
)] + [AGENT_TESTS / name for name in ("test_followups.py", "test_web_agent.py", "test_general_chat.py", "test_link_reader.py", "test_youtube.py", "test_profile.py", "test_file_agent.py", "test_chat_memory.py")]


def main() -> int:
    failed = []
    for path in TESTS:
        name = path.name
        proc = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
        passed = sum(line.startswith("PASS") for line in proc.stdout.splitlines())
        broken = [line for line in proc.stdout.splitlines() if line.startswith("FAIL")]
        status = "ok" if proc.returncode == 0 else "FAILED"
        print(f"{status:<7}{name:<28}{passed} checks passed")
        if proc.returncode != 0:
            failed.append(name)
            print("\n".join(broken) or proc.stdout[-1500:] + proc.stderr[-1500:])
    print("\nAll backend tests passed." if not failed else f"\nFailed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
