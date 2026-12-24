# Fresh A4 replication on Windows

Use a **second extraction** of the [release ZIP](RELEASE_CHECKLIST.md) in a short local path, outside any existing Git checkout. Keep the original ZIP for comparison. The commands below write new outputs at the same paths as the reference results. Run them in order from that extraction's root in PowerShell. Never run them over the historical experiments.

A4 needs the Build 1 and A3 pools for exclusions, plus fresh A3 case measurements for reanalysis, pooled inference and validity. This procedure rebuilds those prerequisites, the A3 defense comparison and all A4 stages. It uses the archived A2 design and P1 aggregate tables. The separate historical A2 experiments are outside this run.

## Environment

The recorded stack is Windows 11 x64 with CPython 3.12.10. Use PowerShell, Git and `curl.exe` with HTTP range support. The [lock](requirements.lock.txt) pins the installed packages, including Windows-specific wheels. It excludes the editable project. It is a version snapshot without wheel hashes, a package mirror or a guarantee of future availability. Keep Python assertions enabled.

```powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
function Invoke-StudyPython {
    & $py -B @args
    if ($LASTEXITCODE) { throw "Python failed with exit code $LASTEXITCODE" }
}
Invoke-StudyPython -c "import sys; print(sys.version); assert sys.version_info[:3] == (3,12,10)"
Invoke-StudyPython -m pip install -r requirements.lock.txt
Invoke-StudyPython -m pip install --no-build-isolation --no-deps -e .
Invoke-StudyPython -m pip check
$installed = Invoke-StudyPython -m pip freeze --exclude-editable
Compare-Object (Get-Content requirements.lock.txt) $installed
Invoke-StudyPython scripts/reproduce.py --rebuild
Invoke-StudyPython -m pytest -q tests
```

An empty comparison means the package list matches. Investigate any differences before scoring. If a pinned distribution is unavailable, obtain the matching wheel or document the changed environment as a separate run. To capture a candidate lock, save `$installed | Set-Content -Encoding ascii requirements.candidate.txt` and review the diff before replacing any pins. On other platforms the standard-library command in the [README](README.md) remains independent of these wheels.

## Hardware and time budget

The reference machine had a 14-core, 20-thread Intel Core i7-12700H and about 16 GB RAM. The fit code uses CPU PyTorch with one thread per worker, and several stages run three workers. No GPU is required. Plan for at least 20 GB of free disk as a working estimate, plus space for the Python environment and package cache. The three compressed archives total about 1.31 GB. The original local NetFlow, Build 1, A3 and A4 directories occupied about 8.6 GiB together, including extra Build 1 artifacts. Peak memory and temporary disk usage were not recorded.

Observed elapsed times below come from start and completion timestamps in [A3](results/a3/access.jsonl), [A4 strict](results/a4/access.jsonl) and [A4 UNSW](results/a4/unsw/access.jsonl). They are rounded planning figures for the scoring stages.

| Stage | CIC and ToN together | UNSW exploratory |
|---|---:|---:|
| A4 primary | 17 min 15 s | 7 min 28 s |
| A4 strength | 30 min 36 s | 19 min 13 s |
| A4 generality | 11 min 16 s | 5 min 54 s |

A3 scoring took 11 min 1 s across all three datasets, and its defense evaluation took 7 min 56 s. Budget about 1 h 32 min for sequential A4 scoring, plus about 5 min for its pilots. Allow several hours for the complete run. Downloads, cohort scans, training, A3 validation, reduction, bootstrap and distance checks add time. No measured end-to-end duration is available. The large cost projection in Build 1 describes an earlier design.

## Prepare the replication directory

The runners record the Git revision and require reviewed pilot files to be committed before scoring. Initialize a **local** repository only in the second clean extraction. These commands stage the manifest inventory before any data arrives. A configured Git author identity is needed.

```powershell
git init
git config --local core.autocrlf false
$paths = Get-Content SHA256SUMS | ForEach-Object { $_.Substring(66) }
git add -- SHA256SUMS $paths
git commit -m "Record public reference snapshot"
if ($LASTEXITCODE) { throw 'Reference commit failed' }
foreach ($log in 'results/a3/access.jsonl','results/a4/access.jsonl','results/a4/unsw/access.jsonl') {
    Rename-Item -LiteralPath $log -NewName 'reference-access.jsonl'
}
New-Item -ItemType Directory -Path data/build1,data/a3 -Force | Out-Null
```

Keep the same paths and line endings throughout a run. After this point the reference checksums will intentionally differ. The new access logs, freeze files, timings, environment and model digests belong to this replication. Keep them separate from the reference.

## Download and verify the inputs

Review [data terms](DATA_AVAILABILITY.md) first. Use the [UQ portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) or the three Research Data Manager records linked in [DATA_SCOUT.md](DATA_SCOUT.md). Key 0 is UNSW, 1 is ToN and 3 is CIC. The fetcher requests temporary URLs and stores archives under `data/netflow_v3/`. It can resume completed chunks. If the download API changes, save the original ZIPs from the portal as `0.zip`, `1.zip` and `3.zip` in that directory, then start at the hash check. Do not unpack or re-zip them.

```powershell
Invoke-StudyPython scripts/uq_fetch.py 0 1 3
$scout = Get-Content DATA_SCOUT.md -Raw
foreach ($key in 0,1,3) {
    $hash = (Get-FileHash "data/netflow_v3/$key.zip" -Algorithm SHA256).Hash
    if ($scout -notmatch $hash) { throw "Unexpected archive for key $key" }
}
Invoke-StudyPython scripts/uq_sample.py 0 1 3
Invoke-StudyPython scripts/b1_source.py 0 3 1
Invoke-StudyPython scripts/b1_split.py 0 3 1
Invoke-StudyPython scripts/b1_rules.py
Invoke-StudyPython scripts/a3_source.py 0 3 1
Invoke-StudyPython scripts/a3_split.py 0 3 1
```

Sampling checks the embedded member digest and produces the stratified scout and row indices. Both source scripts check archive and sample hashes against the scout document. Stop on mismatches and investigate upstream versions. The rule screen must produce 12 admitted relations. The Build 1 preparation is sufficient here. Repeating its entire historical training grid is unnecessary.

## Refit and score A3

Review each pilot or validation output and its freeze before the corresponding commit. Do not change the settings after inspecting test outcomes. Each commit below records only the listed local replication files.

```powershell
Invoke-StudyPython scripts/a3_run.py pilot
git add -- PILOT_A3.md results/a3/freeze.json results/a3/pilot.csv results/a3/pilot_splits.csv results/a3/cohort.csv
git commit -m "Freeze A3 replication pilot"
if ($LASTEXITCODE) { throw 'Check the A3 pilot commit' }
Invoke-StudyPython scripts/a3_run.py test
Invoke-StudyPython scripts/a3_report.py
Invoke-StudyPython scripts/a3_defense.py validate
git add -- results/a3/defense_freeze.json results/a3/defense_settings.json results/a3/defense_validation.csv
git commit -m "Freeze A3 replication defense validation"
if ($LASTEXITCODE) { throw 'Check the defense commit' }
Invoke-StudyPython scripts/a3_defense.py test
Invoke-StudyPython scripts/a3_defense.py report
Invoke-StudyPython scripts/a3_verify.py --a3-only
```

The existing `DEFENSE_FREEZE_A3.md` describes the reference settings. Check these against the new validation settings. The verification option retains the A3 case, defense and freeze checks and omits historical P1 checks that read private `data/a2/primary.parquet`. The P1 columns and sampler comparisons use archived A2 aggregates. Replaying historical A2 would require its private Build 1 freeze and case artifacts. The original A2 runners enforce a specific freeze digest.

## Draw and fit A4

```powershell
Invoke-StudyPython scripts/a4_census.py
Invoke-StudyPython scripts/a4_source.py strict 1 3
Invoke-StudyPython scripts/a4_source.py repeat 0
Invoke-StudyPython scripts/a4_split.py 1 3 0
Invoke-StudyPython scripts/a4_fit.py mlp 1 3 0
Invoke-StudyPython scripts/a4_fit.py wide 1 3 0
```

Inspect `results/a4/support.csv` before using the repeat exception. The pinned UNSW archive has zero new positive pairs after prior pool exclusion. Keep that branch exploratory. The reference model uses keys 66–80, and the wider model uses 66–70.

## Pilot, freeze and score A4

Run the following block three times in order, setting `$stage` to `primary`, then `strength`, then `general`. Review the pilot CSVs and frozen hashes before each commit. The validation replay checks the shared central setting before strength scoring.

```powershell
$stage = 'primary'
if ($stage -eq 'strength') { Invoke-StudyPython scripts/a4_replay.py }
Invoke-StudyPython scripts/a4_run.py $stage pilot 1 3
Invoke-StudyPython scripts/a4_unsw.py $stage pilot
git add -- "results/a4/${stage}_freeze.json" "results/a4/${stage}_pilot.csv" "results/a4/unsw/${stage}_freeze.json" "results/a4/unsw/${stage}_pilot.csv"
git commit -m "Freeze A4 replication $stage pilots"
if ($LASTEXITCODE) { throw 'Check the A4 pilot commit' }
Invoke-StudyPython scripts/a4_run.py $stage test 1 3
Invoke-StudyPython scripts/a4_unsw.py $stage test
```

If interrupted, inspect the corresponding access log and completion records first. Resume the unfinished invocation with identical code, paths, data and settings. Do not run concurrent writers. Stop on a digest mismatch. Preserve the failed receipts and use a fresh extraction for changed inputs.

## Reduce, audit and report

After all six scoring jobs finish, run the following in order.

```powershell
Invoke-StudyPython scripts/a4_reduce.py primary
Invoke-StudyPython scripts/a4_reduce.py strength
Invoke-StudyPython scripts/a4_reduce.py general
Invoke-StudyPython scripts/a4_audit.py
Invoke-StudyPython scripts/a4_qc.py
Invoke-StudyPython scripts/a4_validity.py
Invoke-StudyPython scripts/a4_handoff.py
Invoke-StudyPython scripts/a4_summary.py
Invoke-StudyPython scripts/a4_check_handoff.py
```

Compare the new `results/a4/table_primary.csv`, split counts, labels, intervals and validity tables with the untouched reference. Report any discrepancies. The report text and several checker assertions encode observations specific to the reference study. Review the narrative against the new numbers before interpreting it. Byte equality is expected for the [archived report rebuild](README.md), while fresh model fits and timestamps can differ. Do not replace the public manifest with hashes from this run.
