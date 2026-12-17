"""Contracts shared across producing, consuming and replaying detection data."""

import hashlib
import unittest
from pathlib import PurePosixPath
from unittest.mock import Mock

import pandas as pd

from detection_dataset_contract import (
    REQUIRED_COLUMNS,
    ContractError,
    classify_inventory,
    read_published_csv,
    validate_bundle_version,
    validate_rows,
)
from detection_dataset_contract.inventory import PARTITION_ARCHIVES, RAW_ARCHIVE, ROOT_FILES, source_archive
from detection_dataset_contract.operations import invalid_upload_boxes, upload_annotation_mask
from detection_dataset_contract.tables import decode_csv, read_detection_csv
from detection_dataset_contract.training import training_rows

HEADER = ",".join(REQUIRED_COLUMNS) + "\n"


class ManagedTests(unittest.TestCase):
    def setUp(self):
        sources = [{"type": "cvat-project", "project_id": 1}, {"type": "s3-csv", "uri": "s3://bucket/data.csv"}]
        self.definition = {"format": "cveta2-managed", "schema_version": 2, "sources": sources}
        self.archives = [
            *PARTITION_ARCHIVES,
            RAW_ARCHIVE,
            "extended/.tasks/task_19.csv.tar.gz",
            source_archive(0),
            source_archive(1),
        ]
        self.extended = {"raw": True, "save_tasks": True, "archives": self.archives}
        self.snapshot = {
            "format": "cveta2-managed-snapshot",
            "schema_version": 4,
            "sources": [dict(source) for source in sources],
            "extended": self.extended,
        }

    def check_version(self):
        names = [*ROOT_FILES, *self.archives]
        mode = classify_inventory(reversed(names))
        self.assertEqual(mode, "managed_v2")
        validate_bundle_version(self.definition, inventory=mode, snapshot=self.snapshot, names=names)

    def test_invalid_s3_sources_are_rejected_even_when_the_snapshot_agrees(self):
        for uri in ("s3://bucket", "s3://bucket/directory/", "s3://user@bucket/key", "s3://bucket/key?token=1"):
            with self.subTest(uri=uri), self.assertRaisesRegex(ContractError, "source URI"):
                self.definition["sources"][1]["uri"] = uri
                self.snapshot["sources"][1]["uri"] = uri
                self.check_version()

    def test_exact_v2_listing_and_ordered_sources(self):
        self.check_version()
        self.snapshot["sources"].reverse()
        with self.assertRaisesRegex(ContractError, "sources disagree"):
            self.check_version()

    def test_files_and_declarations_must_agree(self):
        for field, value in (
            ("raw", False),
            ("save_tasks", False),
            ("save_tasks", 1),
            ("archives", self.archives[:-1]),
            ("archives", [*self.archives, self.archives[0]]),
            ("archives", [*self.archives, "extended/.tasks/task_20.csv.tar.gz"]),
        ):
            self.snapshot["extended"] = {**self.extended, field: value}
            with self.subTest(field=field, value=value), self.assertRaises(ContractError):
                self.check_version()

    def test_no_unknown_files_missing_partitions_aliases_or_duplicates(self):
        names = [*ROOT_FILES, *PARTITION_ARCHIVES]
        for extra in (
            "dataset.csv",
            "notes",
            "tasks.yaml",
            "extended/.tasks/task_01.csv.tar.gz",
            "extended/../dataset.csv",
            "extended/sources/source_00.csv.tar.gz",
        ):
            with self.subTest(extra=extra), self.assertRaises(ContractError):
                classify_inventory([*names, extra])
        for missing in names:
            with self.subTest(missing=missing), self.assertRaises(ContractError):
                classify_inventory(name for name in names if name != missing)

    def test_no_coercion_of_source_id_or_versions(self):
        for obj, key, invalid in (
            (self.definition, "schema_version", 2.0),
            (self.snapshot, "schema_version", "4"),
            (self.snapshot["sources"][0], "project_id", True),
            (self.definition, "format", "unknown"),
        ):
            original = obj[key]
            obj[key] = invalid
            with self.subTest(key=key), self.assertRaises(ContractError):
                self.check_version()
            obj[key] = original


class CaptureTests(unittest.TestCase):
    def test_one_capture_preserves_literal_evidence_and_resolves_each_path_once(self):
        content = (
            "\ufeffobject_id," + HEADER + "0001,a.jpg,a.jpg,007,0,1,2,3,train\n"
            "0002,a.jpg,a.jpg,7,0,1,2,3,train\n0003,b.jpg,b.jpg,,,,,,val\n"
        ).encode()
        resolver = Mock(side_effect=lambda path: PurePosixPath("/data") / path)
        captured = read_published_csv(content, resolve_path=resolver)
        self.assertEqual(captured.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(resolver.call_count, 2)
        self.assertEqual(captured.rows[0].image_path, PurePosixPath("/data/a.jpg"))
        execution = captured.execution_frame()
        self.assertEqual(execution["object_id"].tolist(), ["0001", "0002", "0003"])
        self.assertEqual(execution["instance_label"].tolist(), ["007", "7", None])
        self.assertTrue(pd.isna(execution["bbox_x_tl"].iloc[-1]))
        execution.loc[0, "instance_label"] = "changed"
        self.assertEqual(captured.frame()["instance_label"].tolist(), ["007", "7", ""])
        self.assertEqual(captured.frame()["bbox_x_tl"].tolist(), ["0", "0", ""])

    def test_validation_retains_row_numbers_across_batches(self):
        row = ["a.jpg", "a.jpg", "", "", "", "", "", "train"]
        rows = [[f"{i}.jpg", f"{i}.jpg", *row[2:]] for i in range(8192)]
        with self.assertRaisesRegex(ContractError, "duplicate background at CSV row 8195"):
            validate_rows(REQUIRED_COLUMNS, [*rows, [], rows[0]])

    def test_projection_requires_literal_cells(self):
        for bad in (7, None):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                validate_rows(REQUIRED_COLUMNS, [["a.jpg", "a.jpg", bad, "1", "1", "2", "2", "test"]])

    def test_recovery_is_only_available_to_direct_training(self):
        content = (HEADER + "a.jpg,a.jpg,NA,1,2,1,4,train\n").encode()
        (row,) = training_rows(content, resolve_path=PurePosixPath)
        self.assertEqual(row.coordinates, ("1", "2", "1", "4"))
        with self.assertRaisesRegex(ContractError, "positive area"):
            read_published_csv(content)

    def test_strict_source_and_execution_csv_differ_only_as_documented(self):
        for invalid in (b"a,a\n", b"a,,b\n", b"a,b\n1\n", b"a\n\xff", b'a\n"oops', b"a\nx\x00"):
            with self.subTest(invalid=invalid), self.assertRaises(ContractError):
                decode_csv(invalid)
        content = b"image_name,instance_label,confidence\nNA,001,0.12345678901234566\nNULL,NA,0\n"
        self.assertEqual(decode_csv(content).iloc[0].tolist(), ["NA", "001", "0.12345678901234566"])
        self.assertEqual(read_detection_csv(content).iloc[0].tolist(), ["NA", "001", 0.12345678901234566])

    def test_only_selected_finite_boxes_reach_cvat(self):
        frame = pd.DataFrame(
            {
                "instance_shape": ["deleted", "box", "box", "box"],
                "instance_label": ["cat", "", "dog", "cat"],
                "bbox_x_tl": [None, None, float("inf"), 0],
                "bbox_x_br": [2] * 4,
                "bbox_y_tl": [0] * 4,
                "bbox_y_br": [2] * 4,
            }
        )
        selected = upload_annotation_mask(frame)
        self.assertEqual(selected.tolist(), [False, False, True, True])
        self.assertEqual(invalid_upload_boxes(frame, selected).tolist(), [False, False, True, False])
