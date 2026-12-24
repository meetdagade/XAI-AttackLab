# A3 restart and provenance

For the public release follow the [full pipeline guide](../../FULL_PIPELINE.md). The historical procedure below assumes a private development workspace with A2 case files, local logs and the original freezes.

Run from the repository root with the original .venv and UTF-8 mode. Read the root TODO, PROGRESS and amendment first. Check git status, active jobs and data/a3 logs. Never launch duplicate workers. Authoritative records are the committed freezes, local completion digests and access.jsonl. Preserve prior receipts. Inspect any interrupted attempt and record the interruption before resuming.

The preparation entry point is scripts/a3_prepare.ps1. For Python steps use .venv/Scripts/python -B followed by the script and arguments below, only for unfinished stages. Large intermediates stay under data/a3. In completed runs use only verification for a read-only check of scoring receipts. The verification script also writes local case differences, verification.csv and case-insensitive CSV headers. Report generators rebuild tables. Preserve the committed narrative interpretation when regenerating reports.

1. A2 saved-output analysis uses scripts/a3_replay.py, scripts/a3_stats.py and scripts/a3_posthoc.py. Replay imports only the frozen geometric operations from Study.case without running a model.
2. scripts/a3_run.py pilot trains from grouped manifests, validates and freezes. Review and commit the pilot before scripts/a3_run.py test. Use scripts/a3_report.py to reduce finished scoring.
3. scripts/a3_defense.py validate prepares the additional fits. Commit validation settings before scripts/a3_defense.py test. Use scripts/a3_defense.py report to reduce.
4. scripts/a3_verify.py verifies freeze, access and case digests, complete ratios and shared baseline agreement. It generates the final CSV headers mean_D_A and mean_D_B to distinguish mean drifts from arm names a and b on case-insensitive readers.

The test access log uses UTC. Case files and fitted models are local. File hashes describe the original Windows workspace bytes, including working-tree line endings.
