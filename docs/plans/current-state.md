# Maintenance and verification plan

Baseline `7b6958eb5519485fc6fb70eb3556502d868eed2f`. [Current architecture decisions](../adr/README.md)

1. For a change to the publication format, determine which public check consumes it (`classify_inventory`, `validate_bundle_version` or `validate_rows`). Compare the proposed result with the [existing corpus](../../src/detection_dataset_contract/corpus.json). An incompatible change needs an explicit version and a migration decision for both applications.
2. Exercise the exact inventory and integer version checks, literal identity, reordered headers, background rows, duplicate boxes, path aliases and optional image bounds. From the repository root run `PYTHONPATH=src python -m unittest discover -s tests`. The [test suite](../../tests/test_contract.py) reads the corpus through package resources.
3. When packaging changes, build and install the wheel in a clean environment and run the same suite from outside the source tree. Confirm that the installed corpus is readable and the core package introduces no runtime dependencies. The [tag workflow](../../.github/workflows/pypi.yml) owns publication.

This is the first repository plan and decision record at this baseline.
