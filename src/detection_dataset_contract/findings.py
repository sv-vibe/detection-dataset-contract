"""Positional diagnostics for annotation tables, including frames with duplicate index labels."""

from dataclasses import dataclass
from typing import Literal

type Profile = Literal["cveta2", "clearml-yolo"]


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason and its input positions, preserving the original row ID when available."""

    code: str
    message: str
    severity: Literal["error", "warning"] = "error"
    row_position: int | None = None
    columns: tuple[str, ...] = ()
    related_rows: tuple[int, ...] = ()
    iou: float | None = None
    row_id: object = None
