"""Scientific and publication profiles share row identity and geometry."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pandera.pandas as pa

from detection_dataset_contract import evaluation
from detection_dataset_contract.columns import BOX_COLUMNS
from detection_dataset_contract.evaluation import (
    assign_source_ids,
    normalize_image_ids,
    prepare_scoring_rows,
    valid_row_index,
    validate_dataframes,
)
from detection_dataset_contract.stages import DataFrameValidationError, ValidationStage, schema_for, validate_dataframe


def truth() -> pd.DataFrame:
    return pd.DataFrame(
        [["007", "NA", "0", "0", "10", "10", "test", "007.png", "gt:19"]],
        columns=["image_name", "instance_label", *BOX_COLUMNS, "split", "image_path", "source_row_id"],
        index=[19],
    )


class EvaluationContracts(unittest.TestCase):
    def test_numeric_indexes_do_not_scan_individual_row_labels(self) -> None:
        # Filtering keeps sparse source IDs even when the input had a RangeIndex.
        index = pd.Index(np.arange(1, 2001, 2))
        with patch.object(evaluation, "_missing_index_part", wraps=evaluation._missing_index_part) as scalar:
            self.assertTrue(valid_row_index(index))
        self.assertEqual(scalar.call_count, 0)

    def test_row_index_preserves_sentinels_and_compound_key_checks(self) -> None:
        for index, expected in (
            (pd.Index([], dtype="float64"), True),
            (pd.Index([-2, 0, 9], dtype="int32"), True),
            (pd.Index([0, np.iinfo(np.uint64).max], dtype="uint64"), True),
            (pd.Index([1, 1], dtype="uint32"), False),
            (pd.Index([2, -1], dtype="int64"), False),
            (pd.Index([0.25, -1.0], dtype="float32"), False),
            (pd.Index([0.25, np.nan]), False),
            (pd.Index([1, pd.NA], dtype="Int64"), False),
            (pd.Index(["-1", "001"]), True),
            (pd.MultiIndex.from_tuples([("a", -1), ("b", 0)]), True),
            (pd.MultiIndex.from_tuples([("a", None)]), False),
            (pd.Index([("a", (0, np.nan))], tupleize_cols=False), False),
        ):
            with self.subTest(index=index):
                self.assertEqual(valid_row_index(index), expected)

    def test_scoring_rows_retain_lexical_evidence_and_explain_every_invalid_box(self) -> None:
        gt = truth()
        rows = pd.concat([gt.drop(columns="source_row_id")] * 6, ignore_index=True)
        rows["bbox_x_br"] = ["10", None, "invalid", "nan", "-1", "0"]
        src = assign_source_ids(rows.assign(confidence="0.7"), row_type="prediction")
        original = src.copy(deep=True)
        numeric, reasons = prepare_scoring_rows(src, gt)
        self.assertEqual(numeric.index.tolist(), [0])
        self.assertEqual(numeric["bbox_x_br"].tolist(), [10.0])
        self.assertEqual(numeric["confidence"].dtype, np.dtype("float32"))
        self.assertEqual(numeric["image_name"].tolist(), ["007"])
        self.assertEqual(numeric["instance_label"].tolist(), ["NA"])
        self.assertEqual(
            reasons,
            {
                "pred:1": "invalid_geometry:missing",
                "pred:2": "invalid_geometry:nonnumeric",
                "pred:3": "invalid_geometry:nonfinite",
                "pred:4": "invalid_geometry:reversed_corners",
                "pred:5": "invalid_geometry:zero_area",
            },
        )
        pd.testing.assert_frame_equal(src, original)
        with self.assertRaisesRegex(ValueError, "positive area"):
            validate_dataframes(src, gt)

    def test_geometry_exclusion_cannot_hide_a_fatal_issue(self) -> None:
        for column, value, message in (
            ("confidence", "nan", "confidence"),
            ("instance_label", "background", "reserved"),
            ("instance_label", None, "instance_label"),
        ):
            with self.subTest(column=column, value=value):
                src = truth().assign(confidence=0.5, bbox_x_br=0)
                src[column] = value
                with self.assertRaisesRegex(ValueError, message):
                    prepare_scoring_rows(src, truth())

    def test_distinct_stage_policies_preserve_index_and_source_identity(self) -> None:
        src = truth().assign(confidence=0.5, bbox_x_br=0, source_row_id="pred:45")
        self.assertIsInstance(schema_for(ValidationStage.RAW_PREDICTIONS), pa.DataFrameSchema)
        for stage in ("raw_predictions", "publication_predictions"):
            pd.testing.assert_frame_equal(validate_dataframe(src, stage), src)
        with self.assertRaises(DataFrameValidationError) as raised:
            validate_dataframe(src, "evaluation_predictions")
        finding = raised.exception.findings[0]
        self.assertEqual((finding.row_position, finding.row, finding.source_row_id), (0, 19, "pred:45"))
        self.assertEqual(finding.check, "positive_prediction_geometry")

    def test_optional_publication_confidence_and_empty_populations(self) -> None:
        gt = truth()
        for value in ("", None, "0.5", 1.0):
            src = gt.assign(confidence=value)
            pd.testing.assert_frame_equal(validate_dataframe(src, "publication_ground_truth"), src)
        with self.assertRaises(DataFrameValidationError) as raised:
            validate_dataframe(gt.assign(confidence=1.1), "publication_ground_truth")
        self.assertEqual(raised.exception.findings[0].column, "confidence")
        empty = gt.iloc[:0].assign(confidence=0.5)
        validate_dataframes(empty, gt)
        numeric, reasons = prepare_scoring_rows(empty, gt)
        self.assertTrue(numeric.empty)
        self.assertFalse(reasons)

    def test_scoring_identity_rejects_normalization_collisions_and_invalid_match_keys(self) -> None:
        gt = truth()
        with self.assertRaisesRegex(ValueError, "collision"):
            normalize_image_ids(gt.assign(image_name=7), gt.assign(image_name="7"))
        with self.assertRaisesRegex(ValueError, "row labels"):
            validate_dataframes(gt.assign(confidence=0.25).set_axis([-1]), gt)
        with self.assertRaisesRegex(ValueError, "source_row_id"):
            assign_source_ids(pd.concat([gt, gt]), row_type="ground_truth")
