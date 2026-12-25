"""Detection populations, occurrence identity and numeric inputs to scoring.

The raw prediction profile permits geometry exclusions. Its class, confidence
and row identity checks run over every observation, including excluded boxes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError

from .columns import BOX_COLUMNS, PREDICTION_COLUMNS

BBOX_COLS = list(BOX_COLUMNS)
REQUIRED_COLS_GT = {"image_name", "instance_label", *BOX_COLUMNS}
REQUIRED_COLS_PREDS = set(PREDICTION_COLUMNS)


def normalize_image_ids(*frames: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Copy frames and normalize image IDs; reject lossy collisions across inputs."""
    originals: dict[str, object] = {}
    result: list[pd.DataFrame] = []
    for frame in frames:
        for value in frame["image_name"].unique():
            if pd.isna(value):
                raise ValueError("image_name must not contain missing values.")
            key = str(value)
            if key in originals and value != originals[key]:
                raise ValueError(f"image_name normalization collision for {key!r}.")
            originals[key] = value
        copy = frame.copy()
        copy["image_name"] = copy["image_name"].map(str)
        result.append(copy)
    return tuple(result)


def normalize_scoped_image_ids(
    gt_df: pd.DataFrame, preds_df: pd.DataFrame, image_names: Sequence[object] | None
) -> tuple[pd.DataFrame, pd.DataFrame, list[str] | None]:
    """Normalize both frames together with an optional explicit image scope."""
    if image_names is None:
        gt_df, preds_df = normalize_image_ids(gt_df, preds_df)
        return gt_df, preds_df, None
    gt_df, preds_df, scope = normalize_image_ids(gt_df, preds_df, pd.DataFrame({"image_name": image_names}))
    return gt_df, preds_df, scope["image_name"].tolist()


def validate_split_membership(ground_truth: pd.DataFrame) -> None:
    """Reject leakage when one logical image appears in both validation and test."""
    required = {"image_name", "split"}
    missing = sorted(required - set(ground_truth.columns))
    if missing:
        raise ValueError(f"Ground truth is missing membership column(s): {missing}")
    val_images = set(ground_truth.loc[ground_truth["split"] == "val", "image_name"])
    test_images = set(ground_truth.loc[ground_truth["split"] == "test", "image_name"])
    overlap = sorted(str(value) for value in val_images & test_images)
    if overlap:
        raise ValueError(f"A logical image cannot belong to both val and test; overlapping image_name(s): {overlap}")


def validate_prediction_membership(ground_truth: pd.DataFrame, *predictions: pd.DataFrame) -> None:
    """Check each distinct input population against one canonical image vocabulary."""

    def names(label: str, frame: pd.DataFrame) -> set[object]:
        if "image_name" not in frame:
            raise ValueError(f"{label} is missing the 'image_name' column")
        if frame["image_name"].isna().any() or frame["image_name"].eq("").any():
            raise ValueError(f"{label} contains empty canonical image names")
        return set(frame["image_name"])

    known = names("Ground truth", ground_truth)
    seen = set()
    for frame in predictions:
        if id(frame) in seen:
            continue
        seen.add(id(frame))
        unknown = names("Predictions", frame) - known
        if unknown:
            raise ValueError(
                "Prediction image_name values are outside canonical ground-truth membership: "
                f"{sorted(str(value) for value in unknown)}; evaluation requires image_name='name'"
            )


def conflicting_splits(frame: pd.DataFrame) -> list[object]:
    if "split" not in frame:
        return []
    sizes = frame.groupby("image_name")["split"].nunique(dropna=False)
    return list(sizes[sizes > 1].index)


def validate_split_ownership(frame: pd.DataFrame) -> None:
    if shared := conflicting_splits(frame):
        raise ValueError(f"Each image_name must belong to one split; shared images: {shared}.")


def _missing_index_part(key: object) -> bool:
    if isinstance(key, tuple):
        return any(_missing_index_part(part) for part in key)
    return bool(pd.isna(np.asarray(key, dtype=object)).any())


def validate_row_index(index: pd.Index, name: str) -> None:
    """Match keys must be distinct from the unmatched sentinel and fully observed."""
    if not valid_row_index(index):
        raise ValueError(f"{name} row labels must be unique, nonmissing and distinct from -1.")


def is_real_score_scalar(value: object) -> bool:
    """Check the observed scalar before a NumPy cast can drop a mask or type."""
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or np.ma.is_masked(value):
            return False
        value = value[()]
        if isinstance(value, np.ndarray):
            return False
    scalar = np.asarray(value)
    return scalar.ndim == 0 and scalar.dtype.kind not in "cmMV"


def prediction_confidence(scores: pd.Series) -> npt.NDArray[np.float32]:
    """Convert observed rows to float32 probabilities in their original order."""
    message = "Predictions confidence must be numeric and finite in [0, 1] after float32 conversion."
    values = scores.to_numpy()
    if scores.dtype.kind in "cmMV" or values.dtype.kind in "cmMV":
        raise ValueError(message)
    if values.dtype.kind == "O" and not all(is_real_score_scalar(value) for value in values):
        raise ValueError(message)
    na_conf = int(scores.isna().sum())
    if na_conf:
        raise ValueError(
            f"Predictions 'confidence' column contains {na_conf} NA value(s); "
            "every prediction must have a numeric confidence."
        )
    try:
        with np.errstate(over="ignore", under="ignore"):
            result = values.astype(np.float32, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError(message)
    return result


def valid_source_ids(ids: pd.Series) -> bool:
    return not ids.isna().any() and not ids.astype(str).duplicated().any()


def assign_source_ids(frame: pd.DataFrame, *, row_type: Literal["ground_truth", "prediction"]) -> pd.DataFrame:
    """Keep supplied occurrence IDs or assign stable positional IDs before scoping."""
    result = frame.copy()
    if "source_row_id" in result:
        ids = result["source_row_id"]
        if not valid_source_ids(ids):
            raise ValueError("source_row_id must be unique and nonmissing")
        result["source_row_id"] = ids.astype(str)
    else:
        prefix = "gt" if row_type == "ground_truth" else "pred"
        result["source_row_id"] = [f"{prefix}:{n}" for n in range(len(result))]
    if "object_id" not in result:
        result["object_id"] = result["source_row_id"]
    return result


@dataclass(frozen=True)
class BoxGeometry:
    """Numeric corners and one exclusion code per input position, empty if valid."""

    values: npt.NDArray[np.float64]
    reasons: npt.NDArray[np.str_]


def box_geometry(boxes: pd.DataFrame) -> BoxGeometry:
    """Classify coordinates without mutating or discarding a source occurrence."""
    # Classify a literal 'nan' or infinity as nonfinite. Invalid text gets a
    # separate reason even when another coordinate on that row is nonfinite.
    nonnumeric = np.zeros(len(boxes), dtype=bool)
    try:
        values = boxes.to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError, OverflowError):
        values = np.full(boxes.shape, np.nan)
        for i, row in enumerate(boxes.itertuples(index=False, name=None)):
            for j, value in enumerate(row):
                try:
                    values[i, j] = float(value)
                except (ValueError, TypeError, OverflowError):
                    nonnumeric[i] = True
    reasons = np.select(
        [
            boxes.isna().any(axis=1).to_numpy(),
            nonnumeric,
            ~np.isfinite(values).all(axis=1),
            (values[:, 2:] < values[:, :2]).any(axis=1),
            (values[:, 2:] == values[:, :2]).any(axis=1),
        ],
        ["missing", "nonnumeric", "nonfinite", "reversed_corners", "zero_area"],
        default="",
    )
    return BoxGeometry(values, reasons)


def valid_row_index(index: pd.Index) -> bool:
    if isinstance(index, pd.RangeIndex):
        return -1 not in index
    # Filtering often leaves sparse numeric IDs. NumPy-backed numbers are
    # scalar labels, so they cannot contain missing tuple components.
    if isinstance(index.dtype, np.dtype) and index.dtype.kind in "iuf":
        return index.is_unique and not index.hasnans and -1 not in index
    return index.is_unique and not any(_missing_index_part(key) or key == -1 for key in index)


def _valid_labels(frame: pd.DataFrame) -> bool:
    return not (frame["instance_label"] == "background").any()


def _valid_backgrounds(frame: pd.DataFrame) -> bool:
    unlabelled = frame["instance_label"].isna()
    return bool(frame.loc[unlabelled, BBOX_COLS].isna().all(axis=None))


def _validate_rows(frame: pd.DataFrame, *, prediction: bool, raw: bool = False) -> None:
    """Enforce the metric frame profile while preserving legacy errors and indices."""
    name = "Predictions" if prediction else "Ground-truth"
    columns = REQUIRED_COLS_PREDS if prediction else REQUIRED_COLS_GT
    checks = [
        pa.Check(lambda table: valid_row_index(table.index), name="index", ignore_na=False),
        pa.Check(_valid_labels, name="reserved", ignore_na=False),
        pa.Check(
            (lambda table: table["instance_label"].notna().all()) if prediction else _valid_backgrounds,
            name="label",
            ignore_na=False,
        ),
    ]
    if not raw:
        checks.append(pa.Check(_positive_boxes, name="geometry", ignore_na=False))
    schema = pa.DataFrameSchema(
        {column: pa.Column(nullable=True) for column in columns},
        checks=checks,
        coerce=False,
        unique_column_names=True,
        name=name,
    )
    try:
        # The schema does not coerce, mutate or select columns. Avoid copying wide source metadata.
        schema.validate(frame.copy(deep=False), inplace=True)
    except SchemaError as error:
        check = error.check.name if isinstance(error.check, pa.Check) else error.check
        if check == "index":
            message = f"{name} row labels must be unique, nonmissing and distinct from -1."
        elif check == "reserved":
            message = "'background' is a reserved class label for unmatched detections."
        elif check == "label":
            message = (
                "Predictions instance_label must not be missing."
                if prediction
                else "Ground-truth unlabeled rows must have fully empty boxes."
            )
        elif check == "geometry":
            message = f"{name} boxes must have complete finite numeric coordinates, ordered corners and positive area."
        elif missing := columns.difference(frame.columns):
            message = f"{name} DataFrame is missing columns: {sorted(missing)}"
        else:
            message = f"{name} DataFrame has invalid columns: {error}"
        raise ValueError(message) from error


def _positive_boxes(frame: pd.DataFrame) -> bool:
    boxes = frame.loc[frame["instance_label"].notna(), BBOX_COLS]
    return not (box_geometry(boxes).reasons != "").any()


def validate_dataframes(preds_df: pd.DataFrame, gt_df: pd.DataFrame) -> None:
    """Validate prediction and ground-truth inputs for scoring."""
    validated_prediction_scores(preds_df, gt_df)


def validated_prediction_scores(preds_df: pd.DataFrame, gt_df: pd.DataFrame) -> npt.NDArray[np.float32]:
    """Validate both populations and return scores in the precision used for ranking."""
    _validate_rows(gt_df, prediction=False)
    return validated_predictions(preds_df)


def validated_predictions(preds_df: pd.DataFrame) -> npt.NDArray[np.float32]:
    _validate_rows(preds_df, prediction=True)
    return prediction_confidence(preds_df["confidence"])


def prepare_scoring_rows(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Check all rows once, then return valid predictions and explicit geometry exclusions."""
    _validate_rows(ground_truth, prediction=False)
    _validate_rows(predictions, prediction=True, raw=True)
    scores = prediction_confidence(predictions["confidence"])
    geometry = box_geometry(predictions[BBOX_COLS])
    invalid = geometry.reasons != ""
    excluded = {
        str(key): f"invalid_geometry:{reason}"
        for key, reason in zip(predictions["source_row_id"][invalid], geometry.reasons[invalid], strict=True)
    }
    numeric = predictions.loc[~invalid].assign(
        confidence=scores[~invalid],
        **{column: geometry.values[~invalid, i] for i, column in enumerate(BOX_COLUMNS)},
    )
    return numeric, excluded
