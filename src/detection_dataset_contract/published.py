"""One captured representation for publication, cache lookup and training."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath
from typing import TYPE_CHECKING

from .columns import BOX_COLUMNS, Split
from .errors import ContractError
from .training import Coordinates, ground_truth_rows, parse_box

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, slots=True)
class PublishedRow:
    number: int
    cells: tuple[str, ...]
    image_name: str
    image_path: PurePath
    label: str
    box: Coordinates | None
    split: Split


@dataclass(frozen=True, slots=True)
class PublishedDataset:
    """Immutable original cells, parsed corners and paths resolved relative to the source."""

    sha256: str
    header: tuple[str, ...]
    rows: tuple[PublishedRow, ...]

    def frame(self) -> pd.DataFrame:
        """Return a fresh frame, retaining exact spellings, empty strings and extras."""
        import pandas as pd

        return pd.DataFrame([row.cells for row in self.rows], columns=list(self.header), dtype=object)

    def execution_frame(self) -> pd.DataFrame:
        """Use the original paths and typed coordinates, keeping row order and literal IDs."""
        import pandas as pd

        frame = self.frame().replace("", None)
        for offset, column in enumerate(BOX_COLUMNS):
            frame[column] = pd.Series(
                [row.box[offset] if row.box is not None else None for row in self.rows], dtype=float
            )
        for name in ("confidence", "image_width", "image_height", "width", "height"):
            if name in frame:
                try:
                    frame[name] = frame[name].astype(float)
                except (TypeError, ValueError):
                    # An optional, unrecognized column remains source evidence.
                    pass
        return frame


def _records(
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    resolve_path: Callable[[str], PurePath],
    image_size: Callable[[PurePath], tuple[int, int] | None] | None,
) -> Iterator[PublishedRow]:
    sizes: dict[PurePath, tuple[int, int] | None] = {}
    annotations: dict[str, set[tuple[str, Coordinates]]] = {}
    for cells, row in ground_truth_rows(header, rows, resolve_path, published=True):
        box = None
        if not row.is_background:
            path = row.image_path
            if image_size is not None and path not in sizes:
                sizes[path] = image_size(path)
            size = sizes.get(path)
            try:
                box = parse_box(row.label, row.coordinates, size=size, published=True)
            except ValueError as error:
                raise ContractError(f"CSV row {row.number}: {error}") from error
            if size is None and min(box[:2]) < 0:
                raise ContractError(f"CSV row {row.number}: coordinates outside image bounds")
            seen = annotations.setdefault(row.image_name, set())
            if (row.label, box) in seen:
                raise ContractError(f"CSV row {row.number}: duplicate annotation for {row.image_name!r}")
            seen.add((row.label, box))
        yield PublishedRow(row.number, cells, row.image_name, row.image_path, row.label, box, row.split)


def validate_rows(
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    *,
    resolve_path: Callable[[str], PurePath] = PurePosixPath,
    image_size: Callable[[PurePath], tuple[int, int] | None] | None = None,
) -> None:
    """Check a legacy CSV projection without retaining all source rows."""
    for _ in _records(header, rows, resolve_path, image_size):
        pass


def read_published_csv(content: bytes, *, resolve_path: Callable[[str], PurePath] = PurePosixPath) -> PublishedDataset:
    """Parse, hash and validate the same bytes, accepting legacy empty lines and optional cells."""
    from .tables import records

    reader = records(content)
    header = tuple(next(reader, ()))
    rows = tuple(_records(header, reader, resolve_path, None))
    return PublishedDataset(hashlib.sha256(content).hexdigest(), header, rows)
