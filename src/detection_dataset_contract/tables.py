"""CSV codecs for literal source evidence and the typed execution views."""

import csv
import io
from collections.abc import Hashable, Iterator
from typing import Literal, TypedDict

import pandas as pd

from .errors import ContractError

# Since pandas 3.1 all precision modes use the same converter.
_UNIFIED_PRECISION = tuple(map(int, pd.__version__.split(".")[:2])) >= (3, 1)

_TEXT = (
    "image_name",
    "image_path",
    "instance_label",
    "split",
    "source_row_id",
    "object_id",
    "context_id",
    "model_id",
    "model_name",
    "training_task_id",
    "checkpoint_sha256",
    "row_type",
    "evaluation_status",
    "exclusion_reason",
    "prediction_image_name",
    "matches_pre_threshold",
    "matches_post_threshold",
)
_CVETA_TEXT = (
    *_TEXT,
    "instance_shape",
    "task_name",
    "job_stage",
    "job_state",
    "task_updated_date",
    "created_by_username",
    "subset",
    "source",
    "issue_text",
    "issue_state",
    "s3_image_path",
    "attributes",
)


def records(content: bytes) -> Iterator[list[str]]:
    """Read UTF-8 once, retaining literal NA-like labels, quoting and empty cells."""
    if b"\x00" in content:
        raise ContractError("CSV contains a NUL byte.")
    try:
        yield from csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    except (UnicodeError, csv.Error) as error:
        raise ContractError(f"Cannot read CSV: {error}") from error


def decode_csv(content: bytes) -> pd.DataFrame:
    """Strict, rectangular, non-coercing evidence for verification and publication."""
    reader = records(content)
    header = next(reader, None)
    if not header or not all(header) or len(header) != len(set(header)):
        raise ContractError("CSV must have unique, nonempty column names.")
    rows = []
    for record, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise ContractError(f"CSV record {record} has {len(row)} cells; expected {len(header)}.")
        rows.append(row)
    return pd.DataFrame(rows, columns=header, dtype=object)


class DetectionCsvOptions(TypedDict):
    dtype: dict[Hashable, type[str]]
    keep_default_na: bool
    na_values: list[str]
    encoding: str
    float_precision: Literal["round_trip"] | None


def detection_csv_options(*, source: bool = False) -> DetectionCsvOptions:
    """One typed projection, also usable by callers that delegate decompression to pandas."""
    return DetectionCsvOptions(
        dtype=dict.fromkeys(_CVETA_TEXT if source else _TEXT, str),
        keep_default_na=False,
        na_values=[""],
        encoding="utf-8-sig",
        float_precision=None if source or _UNIFIED_PRECISION else "round_trip",
    )


def read_detection_csv(content: bytes, *, source: bool = False) -> pd.DataFrame:
    """Read a typed annotation table. Source tables also preserve CVAT text fields."""
    if b"\x00" in content:
        raise ContractError("CSV contains a NUL byte.")
    return pd.read_csv(io.BytesIO(content), **detection_csv_options(source=source))
