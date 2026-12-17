# Validate the published dataset at the producer–consumer boundary

[ADR 0002](0002-shared-profiles.md) supersedes the dependency and inventory decisions. The v1 row contract remains supported.

cveta2 publishes annotations that clearml-yolo must interpret with the same image identities, class names and split membership. A dependency-free validator accepts the complete bundle inventory, the decoded bundle version and literal CSV cells so both applications can decide whether the same publication is valid.

The inventory distinguishes a standalone CSV, a managed bundle and an upload bundle by their exact root files. A bundle declares schema version 1 as an integer. The CSV admits reordered headers and extra named columns. A name identifies one canonical path and split. Each image has either one empty background row or distinct labelled boxes with finite, nonnegative pixel corners and positive area. Lexical labels such as `001` survive validation. A caller can supply path resolution and image dimensions to check aliases and upper bounds. The shipped example corpus gives both applications the same accept/reject cases while leaving media access and preparation policy with each application.

[Inventory, version, rows and ContractError](../../src/detection_dataset_contract/__init__.py) · [Packaged cases](../../src/detection_dataset_contract/corpus.json) · [Contract tests](../../tests/test_contract.py) · [Distribution metadata](../../pyproject.toml)
