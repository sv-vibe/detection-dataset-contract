# detection-dataset-contract

[English](./README.md) · [Русский](./README.ru.md) · **Latviešu**

Pārbaudiet cveta2, clearml-yolo un digital-metrics anotācijas ar pandas un Pandera. Tabulu pārbaudei nav vajadzīgs CVAT, ClearML, GPU vai piekļuve attēliem.

```bash
python -m pip install detection-dataset-contract
```

Datu kopas noteikšana

Nododiet visus ClearML versijas relatīvos failu nosaukumus funkcijai `classify_inventory`. Komplektiem nododiet nolasīto YAML un komplekta tipu funkcijai `validate_bundle_version`.

| Tips | Faili | Versija |
|---|---|---|
| `csv` | `dataset.csv` | — |
| `managed` | `dataset.csv`, `dataset.yaml`, `tasks.yaml` | 1 |
| `upload` | `managed` + `sources.tar.gz` | 1 |
| `managed_v2` | `dataset.csv`, `dataset.yaml`, `snapshot.yaml`, `tasks.csv`, `classes.yaml`, `extended/` | `dataset.yaml` 2, `snapshot.yaml` 4 |

Anotāciju nolasīšana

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

Tabulā `original` saglabājas teksts. Tabulā `training` koordinātas ir skaitļi, bet marķējumi `007`, `7` un `NA` paliek atšķirīgi. Tabulas ir neatkarīgas. Pēc labošanas nolasiet failu vēlreiz. `dataset.sha256` identificē nolasītos baitus.

Nododiet funkcijai `validate_rows` galveni un teksta rindas no `csv.reader`. Iekļaujiet `REQUIRED_COLUMNS`, koordinātas norādiet pikseļos. Fonam atstājiet marķējumu un visas četras koordinātas tukšas. Vienā attēlā atkārtots marķējums ar tām pašām koordinātām izraisa `ContractError`. Attēla robežu pārbaudei norādiet `resolve_path` un `image_size`. Gala sadalījumam izmantojiet `train`, `val` vai `test`. Piemēri ir failā `corpus.json`.
