from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_portfolio_source_corpus_is_safe_and_loadable() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "verify_portfolio_source_corpus.py"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert '"document_count": 32' in result.stdout
    assert '"source_file_count": 34' in result.stdout
    assert '"enterprise_policy_file_count": 6' in result.stdout
    assert '"whitelisted_file_count": 40' in result.stdout
    assert "verification passed" in result.stdout
