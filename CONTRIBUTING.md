# Contributing

Thanks for helping improve this project.

## Historical source policy

The eight Python files on the initial `main` snapshot are a byte-for-byte archive of the competition project. Their hashes are recorded in `ORIGINAL_CODE_SHA256.txt`.

Do not silently rewrite those files while describing them as the original implementation. Improvements are welcome, but they should be made on a named branch and documented as a new revision.

Contributions are governed by [`RIGHTS.md`](RIGHTS.md). Contributors must have the right to submit their work and agree that it may be stored, reviewed, displayed, and maintained in this public repository. No broader third-party license is implied.

## Suggested workflow

1. Update `main`.
2. Create one focused branch.
3. Make the smallest coherent change.
4. Validate the affected scripts or data pipeline.
5. Explain behavior and reproducibility changes in the commit or README.
6. Request review before integrating the branch.

Suggested branch names:

```text
refactor/portable-configuration
fix/group-aware-split
feat/dataset-validator
exp/synthetic-data-ablation
test/event-fusion
```

## Commit style

Use short, action-oriented subjects:

```text
✨ feat(data): add dataset integrity validator
⚡ fix(split): group frames by capture sequence
♻️ refactor(config): replace absolute paths with CLI options
✅ test(fusion): cover missing-camera events
📝 docs(results): describe synthetic-data ablation
```

Agent-authored commits should add the `🤖` prefix.

## Development priorities

The most useful next steps are:

1. Move absolute paths into a portable YAML or CLI configuration.
2. Replace image-level splitting with capture-sequence or event-level grouping.
3. Add image/label, class-ID, bounding-box, duplicate, and split-leakage validation.
4. Separate real-only, camera-background synthetic, and fractal-synthetic experiments.
5. Add deterministic seeds and machine-readable run metadata.
6. Add unit tests for event parsing, camera fusion, and CSV export.

## Data and models

Do not commit competition data, personally identifying information, price spreadsheets with restricted provenance, or large model checkpoints. Keep those artifacts outside Git and document how collaborators should obtain or mount them.

## Reproducibility

For any new result, record:

- branch and commit;
- train/validation/test definition;
- dataset counts and integrity-check output;
- model, checkpoint initialization, and hyperparameters;
- random seed;
- evaluation command and metrics;
- known limitations.

Do not describe image-level validation metrics as independent test performance when adjacent frames or capture sequences may cross splits.
