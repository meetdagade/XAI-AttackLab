# Release checklist

Use a history-free export. **Do not make the development repository public**, push its branches to a public remote or use a generic source ZIP. Tracked legacy case files and earlier commits would be exposed. These are repeatable release gates. A checked box in a previous run is no substitute for rechecking a new version.

## Review the candidate

- [ ] Confirm the software author and version in [CITATION.cff](CITATION.cff) against [pyproject.toml](pyproject.toml). Validate against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/1.2.0/schema.json). Confirm MIT coverage for project code.
- [ ] Check each UQ record, attribution and [data restrictions](DATA_AVAILABILITY.md). Keep unverified terms explicit. Ensure redistribution of the selected aggregate material is permitted before publishing.
- [ ] Review every path in [SHA256SUMS](SHA256SUMS) and inspect changed content for individual outcomes, endpoints, credentials, signed URLs, absolute paths and private material. The manifest is also the export allowlist. Include no raw archives, Git metadata, case files, checkpoints, private logs or unreviewed paths.
- [ ] Preserve the A4 exploratory UNSW designation and the distinction between A3 decisions, post hoc analyses, secondary outcomes and new confirmatory results. Reconcile the [summary](RESULTS_SUMMARY_A4.md) with the primary table.
- [ ] Use the [locked environment](FULL_PIPELINE.md#environment). Record the interpreter, package comparison, test results, skips and checker totals.

The builder rejects unreviewed inventory or historical result changes, sensitive patterns and members over 5,000,000 bytes. After inspecting changes, update the independent review_digest pin in scripts/release_guard.py before hashing the script. For a new version, hand-review additions and removals in the manifest. Each line is a lowercase SHA-256, two spaces and a repository-relative POSIX path. Hash the file bytes after replacing CRLF with LF. Never generate the list by recursively including the checkout. Investigate failures before accepting new hashes. The historical CSV digests in the fact index instead reconstruct Windows CRLF, with an LF-only header for renamed A3 columns. Freeze digests cover the historical working files and cannot be verified from the export alone.

## Build the ZIP

Run from the clean reference root with the environment active. Stop on any failure. The ZIP command requires a new destination and runs the full aggregate rebuild before packaging.

```powershell
python -m pip check
python -m pytest -q -rs tests
python scripts/a4_check_handoff.py
python scripts/reproduce.py --zip dist/XAI-AttackLab-0.1.0.zip
python scripts/release_guard.py dist/XAI-AttackLab-0.1.0.zip
Get-FileHash dist/XAI-AttackLab-0.1.0.zip -Algorithm SHA256
```

- [ ] Record the reference revision privately and the ZIP digest separately. The standard-library reproduction command should return six matching point estimates.
- [ ] Confirm the 17 rebuilt files match. The reference checker verifies 54 sources, 2,747 rows and 40,322 numbers. A changed release may require a documented new baseline.
- [ ] Extract the ZIP into an empty directory away from the checkout. Confirm its contents are exactly the manifest paths plus `SHA256SUMS`. Review all included JSON, CSV and access records for unintended disclosure.

## Separate private review only

For the local candidate only, append --pending-outcomes to the ZIP command and use a new destination ending in -pending-author-approval.zip. Verify with the same commands plus python scripts/reproduce_from_outcomes.py. Check the notice and both outcome tests. Never publish this candidate. Aggregate-only extractions skip both outcome tests.

## Verify the extracted release

From the extracted root, use the locked environment and run the following.

```powershell
python -I -S scripts/reproduce.py
python scripts/reproduce.py --rebuild
python scripts/a4_check_handoff.py
python -m pytest -q -rs tests
```

- [ ] Verify there is no dependency on a local data directory, an editable installation pointing at the development checkout or network access. Apart from the two candidate tests, only the historical paired-row, monitor and TM1 raw-log tests should skip in the public snapshot.
- [ ] Test fresh installation and, if claiming end-to-end replication, complete the [full pipeline](FULL_PIPELINE.md) in another extraction. Record discrepancies and external prerequisites. Do not infer a fresh model replication from an aggregate rebuild.
- [ ] Publish only the reviewed ZIP or its pristine contents in a new history-free repository. Confirm the public download matches the recorded digest. Keep the private development remote and all new experiment outputs separate.
