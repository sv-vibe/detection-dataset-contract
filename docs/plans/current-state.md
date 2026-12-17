# Maintenance and verification plan

Baseline `7b6958eb5519485fc6fb70eb3556502d868eed2f`. [Current architecture decisions](../adr/README.md)

1. For a change to the publication format, determine which public check consumes it (`classify_inventory`, `validate_bundle_version` or `validate_rows`). Compare the proposed result with the [existing corpus](../../src/detection_dataset_contract/corpus.json). An incompatible change needs an explicit version and a migration decision for both applications.
2. Exercise the exact inventory and integer version checks, literal identity, reordered headers, background rows, duplicate boxes, path aliases and optional image bounds. From the repository root run `uv run --locked python -m unittest discover -s tests`. The [test suite](../../tests/test_contract.py) reads the corpus through package resources.
3. When packaging changes, build and install the wheel in a clean environment and run the same suite from outside the source tree. Confirm that the installed corpus is readable and the Pandera profiles work without any service, detector or tracking SDK. The [tag workflow](../../.github/workflows/pypi.yml) owns publication.
4. Exercise both cveta2 publication layouts with the consumer reader. Check managed source ordering, edited drafts, repair lineage, training cache hits and misses, scoring exclusions, fixed thresholds, reporting and publication workers. Check both a source pairing and locally built wheels. Only a separate run against the published wheels qualifies a release.
5. Release the contract first. Raise the minimum accepted version in cveta2 and digital-metrics to the release containing these APIs. After digital-metrics publishes, update both exact CY pins with `uv add` and rerun the installed suites. Keep the existing report generator pin unless the workbook interface changes. Never publish a consumer against a version lacking its imports.

## Local development before publication

Keep the three consumer checkouts alongside this repository. Run `uv sync --locked --dev` once in each consumer. From a consumer root, the [paired launcher](../../scripts/paired) adds the local contract to one process and its Python children. In clearml-yolo it also selects the sibling digital-metrics checkout. It writes no local dependency paths to manifests or locks.

```bash
../detection-dataset-contract/scripts/paired python -m pytest -q --ignore=tests/integration
```

Use the same prefix before `cveta2`, `cy` or `cy-train` for local workflow checks. A subprocess that supplies its own interpreter needs the same packages installed there. The launcher is a development check. Build wheels and repeat outside the source tree to test distribution contents.

From the contract root, run `uv run --locked python scripts/check_workflow.py` for the [cross-project check](../../scripts/check_workflow.py). It builds a managed preview with the cveta2 fixtures, substitutes the ClearML listing and download API, then processes the same files through CY and digital-metrics. It tests three training formats, cache reuse and exact detection counts. The fixture supplies real local images and two repaired annotations. No live service or GPU is involved.
