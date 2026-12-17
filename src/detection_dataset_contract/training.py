"""Pure training preparation rules shared with strict ground truth validation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched
from math import isfinite
from pathlib import PurePath
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import pandera.pandas as pa

from .columns import REQUIRED_COLUMNS, SPLITS, Split
from .errors import ContractError
from .identity import ImageOwners, publication_identity

type Coordinates = tuple[float, float, float, float]

MINIMUM_IMAGE_DIMENSION = 10
NATIVE_IMAGE_EXTENSIONS = frozenset(
    {"avif", "bmp", "dng", "heic", "heif", "jp2", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp"}
)


def bounds_error(box: Coordinates, size: tuple[int, int]) -> str | None:
    """Check only the newly measured image bounds for previously parsed corners."""
    width, height = size
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return f"coordinates are outside image bounds 0..{width} x 0..{height}"
    return None


def parse_box(
    label: str, coordinates: tuple[str, str, str, str], *, size: tuple[int, int] | None = None, published: bool = False
) -> Coordinates:
    """Parse literal pixel corners, retaining every actionable training error."""
    reasons: list[str] = []
    if not label:
        reasons.append("missing label")
    if "" in coordinates:
        reasons.append("incomplete coordinates")
        raise ValueError("; ".join(reasons))
    try:
        x1, y1, x2, y2 = map(float, coordinates)
    except ValueError as error:
        reasons.append("coordinates must be numeric")
        raise ValueError("; ".join(reasons)) from error
    box = x1, y1, x2, y2
    if not all(map(isfinite, box)):
        reasons.append("coordinates must be finite")
        raise ValueError("; ".join(reasons))
    if x2 <= x1 or y2 <= y1:
        reasons.append("box must have positive area" if published else "box width and height must be positive")
    if size is not None and (reason := bounds_error(box, size)):
        reasons.append(reason)
    if reasons:
        raise ValueError("; ".join(reasons))
    return box


@dataclass(frozen=True, slots=True)
class TrainingRow:
    """Raw geometry may be rejected per annotation once the image size is known."""

    number: int
    image_name: str
    image_path: PurePath
    label: str
    coordinates: tuple[str, str, str, str]
    split: Split

    @property
    def is_background(self) -> bool:
        return not self.label and not any(self.coordinates)


def published_schema() -> pa.DataFrameSchema:
    """The final, uncoerced CSV projection. Image-level checks need the caller's resolver."""
    import pandera.pandas as pa

    columns = {name: pa.Column(str) for name in REQUIRED_COLUMNS}
    for name in ("image_name", "image_path"):
        columns[name].checks.append(pa.Check.ne("", name="identity"))
    columns["split"].checks.append(pa.Check.isin(SPLITS, name="final_split"))
    return pa.DataFrameSchema(columns, coerce=False)


def ground_truth_rows(
    header: Sequence[str], rows: Iterable[Sequence[str]], resolve_path: Callable[[str], PurePath], *, published: bool
) -> Iterator[tuple[tuple[str, ...], TrainingRow]]:
    """One CSV projection for strict publication and recoverable training preparation."""
    import pandas as pd
    import pandera.pandas as pa

    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ContractError(f"duplicate CSV headers: {duplicates}")
    missing = set(REQUIRED_COLUMNS).difference(header)
    if missing:
        raise ContractError(f"missing required columns: {sorted(missing)}")
    indices = [header.index(name) for name in REQUIRED_COLUMNS]
    identities = ImageOwners()
    paths: dict[str, PurePath] = {}
    backgrounds: dict[str, bool] = {}
    schema = published_schema()
    numbered = ((number, row) for number, row in enumerate(rows, start=2) if row)
    # Bound temporary Pandera frames even for callers passing a streaming csv.reader.
    for batch in batched(numbered, 8192):
        data = [tuple(row[i] if i < len(row) else "" for i in indices) for _, row in batch]
        frame = pd.DataFrame(data, columns=list(REQUIRED_COLUMNS), index=[n for n, _ in batch], dtype=object)
        try:
            schema.validate(frame, inplace=True)
        except pa.errors.SchemaError as error:
            reason = "required cells must be literal strings"
            if isinstance(error.check, pa.Check):
                if error.check.name == "identity":
                    reason = f"empty {error.schema.name}"
                elif error.check.name == "final_split":
                    reason = "invalid final split"
            cases = error.failure_cases
            location = (
                f"CSV row {cases.iloc[0]['index']}" if isinstance(cases, pd.DataFrame) and not cases.empty else "CSV"
            )
            raise ContractError(f"{location}: {reason}") from error
        for (number, original), values in zip(batch, data, strict=True):
            name, raw_path, label, left, top, right, bottom, split = values
            if raw_path not in paths:
                paths[raw_path] = resolve_path(raw_path)
            path = paths[raw_path]
            if not published and label == "background":
                from .stages import DataFrameValidationError, ValidationFinding, ValidationStage

                stage = ValidationStage.RAW_GROUND_TRUTH
                finding = ValidationFinding(stage, "instance_label", number, "reserved_background_label", label)
                raise DataFrameValidationError(stage, (finding,))
            publication_identity(name, path, label, number)
            identities.claim(name, path, split, number)
            row = TrainingRow(number, name, path, label, (left, top, right, bottom), cast(Split, split))
            background = row.is_background
            if name in backgrounds:
                if backgrounds[name] != background:
                    raise ContractError(f"CSV row {number}: mixed background and annotation for {name!r}")
                if background:
                    raise ContractError(f"duplicate background at CSV row {number} for {name!r}")
            backgrounds[name] = background
            cells = tuple(original[: len(header)]) + ("",) * max(0, len(header) - len(original))
            yield cells, row
    if not backgrounds:
        raise ContractError("CSV contains no data rows")


def training_rows(content: bytes, *, resolve_path: Callable[[str], PurePath]) -> tuple[TrainingRow, ...]:
    """Decode v1 projection for callers that can recover from invalid training boxes."""
    from .tables import records

    reader = records(content)
    return tuple(row for _, row in ground_truth_rows(next(reader, []), reader, resolve_path, published=False))
