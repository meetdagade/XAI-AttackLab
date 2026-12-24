# Contributing to XAI-AttackLab

Thank you for your interest in reproducing or extending **XAI-AttackLab**.

## Ground Rules

1. **Aggregate-only policy:** Never open a pull request or issue containing raw network flow files, IP addresses, model weights, or per-case traces.
2. **Reproducibility first:** Run `python scripts/reproduce.py` and `python -m pytest -q tests` before submitting code changes.
3. **Protocol honesty:** Keep exploratory checks clearly labeled and separate from frozen protocol results (`AMENDMENT_A*.md`).

## Reporting Issues

Use the [Reproducibility & Bug Report](.github/ISSUE_TEMPLATE/reproducibility.md) template and include your Python version, OS, and the exact command output.
