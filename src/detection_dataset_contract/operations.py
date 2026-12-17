"""Small input projections used before conversion, comparison of tasks and CVAT writes."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pandera.pandas as pa

from .cells import image_name
from .columns import BOX_COLUMNS
from .evaluation import box_geometry
from .findings import Finding

BASELINE_COLUMNS = ("job_stage", "job_state", "task_id")
UPLOAD_COLUMNS = ("image_name", "instance_label")
MERGE_COLUMNS = (*UPLOAD_COLUMNS, "instance_shape", *BOX_COLUMNS)
EXPORT_COLUMNS = ("image_name", "instance_shape", "split")


def upload_annotation_mask(annotations: pd.DataFrame) -> pd.Series:
    """Only labelled, nondeleted rows become shapes. Review issues can be unlabelled."""
    if "instance_label" not in annotations:
        return pd.Series(data=False, index=annotations.index)
    labelled = annotations["instance_label"].notna() & annotations["instance_label"].astype(str).str.strip().ne("")
    if "instance_shape" in annotations:
        labelled &= annotations["instance_shape"].ne("deleted")
    return labelled


def invalid_upload_boxes(annotations: pd.DataFrame, labelled: pd.Series) -> pd.Series:
    """CVAT writes require finite corners on selected rows, including review siblings."""
    if not set(BOX_COLUMNS).issubset(annotations):
        return labelled
    cells = annotations[list(BOX_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    valid = pd.Series(np.isfinite(cells.to_numpy(dtype=float, na_value=np.nan)).all(axis=1), index=annotations.index)
    return labelled & ~valid


def _dimension(value: object) -> bool:
    try:
        size = float(str(value))
    except ValueError:
        return False
    return size > 0 and size.is_integer()


def _valid_boxes(frame: pd.DataFrame) -> pd.Series:
    """Boxes outside image bounds remain eligible for clipping by the exporter."""
    boxes = frame["instance_shape"].eq("box")
    accepted = ~boxes
    accepted.loc[boxes] = box_geometry(frame.loc[boxes, list(BOX_COLUMNS)]).reasons == ""
    return accepted


def export_issues(frame: pd.DataFrame) -> Iterator[Finding]:
    """Report errors in input order without requiring annotation fields on negative-only tables."""
    has_boxes = frame["instance_shape"].eq("box").any()
    required = {"image_width", "image_height"}
    if has_boxes:
        required.update(("instance_label", *BOX_COLUMNS))
    missing = required.difference(frame.columns)
    if missing:
        yield Finding("missing_column", "Missing export columns", columns=tuple(sorted(missing)))
        return
    columns = {
        "image_name": pa.Column(
            checks=pa.Check(image_name, element_wise=True, ignore_na=False, name="invalid_image_name"), nullable=True
        ),
        **{
            key: pa.Column(
                checks=pa.Check(_dimension, element_wise=True, ignore_na=False, name="invalid_dimension"), nullable=True
            )
            for key in ("image_width", "image_height")
        },
    }
    checks = []
    if has_boxes:
        checks = [
            pa.Check(
                lambda df: (
                    df["instance_shape"].ne("box") | df["instance_label"].map(lambda x: isinstance(x, str) and x != "")
                ),
                ignore_na=False,
                name="invalid_label",
            ),
            pa.Check(_valid_boxes, ignore_na=False, name="invalid_bbox"),
        ]
    try:
        pa.DataFrameSchema(columns, checks=checks).validate(frame.reset_index(drop=True), lazy=True)
    except pa.errors.SchemaErrors as error:
        for failure in error.failure_cases.sort_values("index", kind="stable").itertuples(index=False):
            index = int(failure.index)
            yield Finding(failure.check, "Invalid export row", row_position=index, row_id=frame.index[index])
