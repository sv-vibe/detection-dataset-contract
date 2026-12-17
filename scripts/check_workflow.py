"""Rehearse a managed cveta2 -> CY -> digital-metrics handoff in local checkouts."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def produce(root: Path) -> None:
    import pytest
    from cveta2 import ManagedDataset
    from tests.managed.test_verification import make_publication_draft

    with pytest.MonkeyPatch.context() as patch:
        directory, _ = make_publication_draft(root, patch)
        result = ManagedDataset.open(directory).verify(for_publish=True, output=root / "review")
        assert result.ready, result.blockers
        assert result.autofixes == 2
        assert result.preview_directory is not None
        (root / "preview.path").write_text(str(result.preview_directory), encoding="utf-8")


def consume(root: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from clearml_yolo.adapters.storage.dataset_cache import cached_dataset
    from clearml_yolo.adapters.storage.file_io import read_ground_truth
    from clearml_yolo.application.ground_truth import resolve_ground_truth
    from clearml_yolo.entrypoints.composition import build_dependencies
    from digital_metrics import evaluate_fixed

    directory = Path((root / "preview.path").read_text(encoding="utf-8"))
    names = [path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()]
    downloads = []

    def download(*, files, **_):
        downloads.append(files)
        return str(directory)

    version = SimpleNamespace(
        id="local",
        project="Quality/Steel",
        name="defects",
        version="2",
        is_final=lambda: True,
        list_files=lambda: names,
        get_local_copy=download,
    )
    sdk = SimpleNamespace(Dataset=SimpleNamespace(get=lambda **_: version))
    with patch.dict(sys.modules, clearml=sdk):
        resolved = resolve_ground_truth({"dataset_id": version.id}, task=None, deps=build_dependencies())
    assert downloads == [["dataset.csv", "dataset.yaml", "snapshot.yaml"]]
    assert resolved.capture is not None and resolved.capture.table.sha256 == resolved.csv_sha256
    for fmt in ("ndjson", "flat", "coco"):
        with cached_dataset(resolved.source, root / "cache", dataset_format=fmt) as prepared:
            assert prepared.data.is_file()
            stamp = prepared.data.stat().st_mtime_ns
        with cached_dataset(resolved.source, root / "cache", dataset_format=fmt) as reused:
            assert reused.cache_identity == prepared.cache_identity
            assert reused.data.stat().st_mtime_ns == stamp
    truth = read_ground_truth(resolved.source).execution
    predictions = truth.assign(confidence=0.9)
    result = evaluate_fixed(truth, predictions, predictions, classes=["Кромка"], thresholds={"Кромка": 0.5})
    counts = result.metrics["Кромка"]
    assert (counts.tp, counts.fp, counts.fn) == (2, 0, 0)
    print("Managed preview, three training formats, cache reuse and fixed scoring passed.")


def rehearse() -> None:
    with TemporaryDirectory() as work:
        root = Path(work)
        for checkout, stage in (("cveta2", "produce"), ("clearml-yolo", "consume")):
            directory = HERE.parents[1] / checkout
            env = dict(os.environ, PYTHONPATH=str(directory), CVETA2_CONFIG=str(root / "config.yaml"), CY_HOME=work)
            env.pop("CVETA2_GLOBAL_CONFIG", None)
            subprocess.run(
                [str(HERE / "paired"), "python", "-B", str(Path(__file__).resolve()), stage, work],
                cwd=directory,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        rehearse()
    else:
        {"produce": produce, "consume": consume}[sys.argv[1]](Path(sys.argv[2]))
