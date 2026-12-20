# detection-dataset-contract

**English** · [Русский](./README.ru.md) · [Latviešu](./README.lv.md)

Validate detection annotations for cveta2, clearml-yolo and digital-metrics using pandas and Pandera. Table validation runs without CVAT, ClearML, a GPU or image access.

```bash
python -m pip install detection-dataset-contract
```

## Identify a dataset

Pass all relative filenames of a ClearML version to `classify_inventory`. For bundles, pass the parsed YAML and inventory type to `validate_bundle_version`.

| Type | Files | Version |
|---|---|---|
| `csv` | `dataset.csv` | — |
| `managed` | `dataset.csv`, `dataset.yaml`, `tasks.yaml` | 1 |
| `upload` | `managed` + `sources.tar.gz` | 1 |
| `managed_v2` | `dataset.csv`, `dataset.yaml`, `snapshot.yaml`, `tasks.csv`, `classes.yaml`, `extended/` | `dataset.yaml` 2, `snapshot.yaml` 4 |

## Read annotations

```python
from pathlib import Path

from detection_dataset_contract import read_published_csv

path = Path("dataset.csv").resolve()
dataset = read_published_csv(
    path.read_bytes(), resolve_path=lambda name: (path.parent / name).resolve()
)
original = dataset.frame()
training = dataset.execution_frame()
```

`original` retains strings. In `training`, coordinates are numeric and labels such as `007`, `7` and `NA` remain distinct. The two tables are independent. Read the file again after edits. `dataset.sha256` identifies the bytes read.

Pass the header and string rows from `csv.reader` to `validate_rows`. Include `REQUIRED_COLUMNS` and use pixel coordinates. For background, leave the label and all four coordinates empty. Repeating the same label and coordinates for an image raises `ContractError`. Supply `resolve_path` and `image_size` to check image bounds. Use `train`, `val` or `test` for final splits. See `corpus.json` for test cases.
