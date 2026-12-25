"""Verification profiles share checks without dropping positions, cells or stricter rules."""

import unittest
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pandas as pd

from detection_dataset_contract.cells import is_missing, number
from detection_dataset_contract.columns import BOX_COLUMNS
from detection_dataset_contract.verification import (
    managed_fields,
    publication_issue,
    schema_issues,
)

_BOX = {
    "image_name": "one.jpg",
    "image_width": "40",
    "image_height": "40",
    "instance_shape": "box",
    "instance_label": "007",
    "bbox_x_tl": "2",
    "bbox_y_tl": "3",
    "bbox_x_br": "12",
    "bbox_y_br": "13",
    "split": "",
}


class VerificationTest(unittest.TestCase):
    def test_native_floats_check_missing_values_without_numpy_dispatch(self) -> None:
        with patch.object(np, "isnan", wraps=np.isnan) as array_check:
            self.assertTrue(is_missing(float("nan")))
            self.assertFalse(is_missing(float("inf")))
            self.assertFalse(is_missing(0.0))
        self.assertEqual(array_check.call_count, 0)

    def test_numeric_cells_keep_missing_and_invalid_values_distinct(self) -> None:
        for cell, missing, parsed in (
            (0, False, 0.0),
            (-1.5, False, -1.5),
            (10**400, False, None),
            (True, False, None),
            (np.bool_(False), False, None),
            (np.int64(2), False, 2.0),
            (np.float32("nan"), True, None),
            (float("nan"), True, None),
            (float("inf"), False, None),
            (pd.NA, True, None),
            ("", True, None),
            ("NA", False, None),
            ("001", False, 1.0),
            (Decimal("0.75"), False, 0.75),
            (Fraction(1, 2), False, 0.5),
        ):
            with self.subTest(cell=cell):
                self.assertEqual(is_missing(cell), missing)
                self.assertEqual(number(cell), parsed)

    def test_shared_fields_match_both_independent_schemas(self) -> None:
        frame = pd.DataFrame(
            [
                _BOX,
                {**_BOX, "instance_label": "NA", "bbox_x_br": "4"},
                {**_BOX, "split": "invalid", "bbox_y_tl": "-3"},
                {**_BOX, "image_name": "nested/file.jpg", "bbox_x_tl": "inf"},
                {**_BOX, "split": "invalid", "instance_shape": "deleted"},
            ],
            index=["a", "a", "b", "c", "b"],
        )
        original = frame.copy()
        source, working, training = managed_fields(frame, renames={0: "car"}, paths=["/one.jpg"] * len(frame))

        pd.testing.assert_frame_equal(original, frame)
        self.assertEqual(list(working["instance_label"])[:2], ["car", "NA"])
        self.assertEqual(source, schema_issues(frame, "cveta2"))
        self.assertEqual(training, schema_issues(working, "clearml-yolo", allow_empty_split=True))
        self.assertEqual(
            [(f.row_position, f.row_id) for f in training if f.code == "invalid_split"], [(2, "b"), (4, "b")]
        )
        self.assertEqual([f.row_position for f in training if f.code == "invalid_box_area"], [1])
        self.assertTrue(any(f.code == "negative_coordinate" for f in training))
        self.assertTrue(any(f.code == "invalid_coordinate" for f in training))
        self.assertTrue(any(f.code == "invalid_image_name" for f in training))
        self.assertTrue(any(f.code == "invalid_negative" for f in source))
        self.assertFalse(any(f.code == "invalid_negative" for f in training))

    def test_pending_cells_do_not_make_the_training_split_header_optional(self) -> None:
        frame = pd.DataFrame([_BOX]).drop(columns=["split"])
        source, _, training = managed_fields(frame, renames={}, paths=["/one.jpg"])
        self.assertFalse(source)
        self.assertEqual([(f.code, f.columns) for f in training], [("missing_column", ("split",))])

    def test_publication_rejects_two_backgrounds_for_resolved_path_aliases(self) -> None:
        background = {**_BOX, **dict.fromkeys(BOX_COLUMNS, ""), "split": "val", "instance_label": ""}
        frame = pd.DataFrame([{**background, "image_path": path} for path in ("/link/one.jpg", "/local/one.jpg")])
        self.assertFalse(schema_issues(frame, "clearml-yolo"))

        issue = publication_issue(frame, {0: "/local/one.jpg", 1: "/local/one.jpg"})

        self.assertIsNotNone(issue)
        assert issue is not None
        self.assertEqual(issue.row_position, 1)
        self.assertNotIn("/local", issue.message)

    def test_image_name_rejects_nul_before_file_access(self) -> None:
        frame = pd.DataFrame([{**_BOX, "image_name": "one\0.jpg"}])
        self.assertEqual([issue.code for issue in schema_issues(frame, "cveta2")], ["invalid_image_name"])
