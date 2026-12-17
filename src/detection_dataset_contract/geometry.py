"""Bounded duplicate and class-conflict detection for valid annotations."""

from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from datetime import date, time, timedelta
from decimal import Decimal
from numbers import Number
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .cells import is_missing, nonnegative_id, number
from .columns import BOX_COLUMNS
from .findings import Finding, Profile

_NULL = object()


# Preserve type-sensitive equality across the supported nested scientific values.
def _canonical(value: object) -> Hashable:
    """Hash nested extras without converting the caller's lexical cells."""
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, bytearray):
        return (bytearray, bytes(value))
    if isinstance(value, memoryview):
        return (memoryview, value.format, value.shape, value.tobytes())
    if isinstance(value, pd.Series):
        return (
            pd.Series,
            _canonical(value.name),
            _canonical(value.index),
            tuple(_canonical(cell) for cell in value),
        )
    if isinstance(value, pd.DataFrame):
        return (
            pd.DataFrame,
            _canonical(value.index),
            _canonical(value.columns),
            tuple(tuple(_canonical(cell) for cell in row) for row in value.itertuples(index=False, name=None)),
        )
    if isinstance(value, pd.Index):
        return (
            pd.Index,
            tuple(_canonical(name) for name in value.names),
            tuple(_canonical(cell) for cell in value),
        )
    if isinstance(value, np.ndarray):
        return (np.ndarray, value.shape, tuple(_canonical(cell) for cell in value.flat))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_canonical(cell) for cell in value))
    if isinstance(value, dict):
        return (
            dict,
            frozenset((_canonical(key), _canonical(cell)) for key, cell in value.items()),
        )
    if isinstance(value, (set, frozenset)):
        return (type(value), frozenset(_canonical(cell) for cell in value))
    if value is None or value is pd.NA or value is pd.NaT:
        return _NULL
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return _NULL
    if isinstance(value, (np.datetime64, np.timedelta64)) and np.isnat(value):
        return _NULL
    if isinstance(value, (Number, Decimal, date, time, timedelta, np.generic)):
        # Scalar library types have value equality; arbitrary user-defined
        # objects need not have a usable hash or boolean equality operation.
        return cast("Hashable", value)
    raise TypeError(f"No structural equality contract for {type(value).__name__}")


def _ious(box: NDArray[np.float64], others: NDArray[np.float64]) -> NDArray[np.float64]:
    # Scale each pair's axes before multiplying lengths. IoU is invariant
    # under this scaling, even when valid finite pixel areas overflow floats.
    scales = np.maximum(box[2:], others[:, 2:])
    box_min, box_max = box[:2] / scales, box[2:] / scales
    other_min, other_max = others[:, :2] / scales, others[:, 2:] / scales
    intersections = np.maximum(0, np.minimum(box_max, other_max) - np.maximum(box_min, other_min))
    intersection_areas = intersections[:, 0] * intersections[:, 1]
    box_lengths = box_max - box_min
    other_lengths = other_max - other_min
    box_areas = box_lengths[:, 0] * box_lengths[:, 1]
    areas = other_lengths[:, 0] * other_lengths[:, 1]
    unions = box_areas + areas - intersection_areas
    overlaps: NDArray[np.float64] = np.divide(intersection_areas, unions, out=np.zeros_like(unions), where=unions > 0)
    return overlaps


def _overlap(
    box: NDArray[np.float64],
    retained: NDArray[np.float64],
    positions: list[int],
    threshold: float,
) -> tuple[int, float] | None:
    if not positions:
        return None
    overlaps = _ious(box, retained[: len(positions)])
    matches = np.flatnonzero(overlaps >= threshold)
    if not len(matches):
        return None
    match = int(matches[0])
    return positions[match], float(overlaps[match])


def find_class_conflicts(frame: pd.DataFrame, groups: list[tuple[int, ...]], *, iou_threshold: float) -> list[Finding]:
    """Report both endpoints of every overlapping cross-class pair per image.

    ``frame`` uses original row positions as its index and already-valid labels
    and geometry. Every boxed row participates, including later duplicates;
    empty negative rows do not. Working arrays are linear in one image group,
    although reporting every conflicting pair can itself require quadratic space.
    """
    issues: list[Finding] = []
    labels = frame["instance_label"].to_numpy(copy=False)
    columns = [frame[column].to_numpy(copy=False) for column in BOX_COLUMNS]
    for group in groups:
        if len(group) <= 1:
            continue
        positions = sorted(group)
        offsets = frame.index.get_indexer(pd.Index(positions))
        group_boxes = np.empty((len(group), 4), dtype=np.float64)
        boxed_positions: list[int] = []
        boxed_labels: list[object] = []
        for position, raw_offset in zip(positions, offsets, strict=True):
            offset = int(raw_offset)
            raw_box = [column[offset] for column in columns]
            if any(_canonical(value) is _NULL or value == "" for value in raw_box):
                continue
            group_boxes[len(boxed_positions)] = np.asarray(raw_box, dtype=np.float64)
            boxed_positions.append(position)
            boxed_labels.append(labels[offset])
        for first, position in enumerate(boxed_positions):
            overlaps = _ious(group_boxes[first], group_boxes[first + 1 : len(boxed_positions)])
            for raw_match in np.flatnonzero(overlaps >= iou_threshold):
                match = int(raw_match)
                second = first + 1 + match
                if boxed_labels[first] == boxed_labels[second]:
                    continue
                other_position = boxed_positions[second]
                iou = float(overlaps[match])
                message = (
                    f"Overlapping boxes have conflicting classes {boxed_labels[first]!r} and {boxed_labels[second]!r}."
                )
                for endpoint, related in (
                    (position, other_position),
                    (other_position, position),
                ):
                    issues.append(
                        Finding(
                            code="class_conflict",
                            message=message,
                            row_position=endpoint,
                            columns=("instance_label", *BOX_COLUMNS),
                            related_rows=(related,),
                            iou=iou,
                        )
                    )
    return issues


# Representatives must pass full equality and then IoU in original input order.
def find_duplicates(frame: pd.DataFrame, groups: list[tuple[int, ...]], *, iou_threshold: float) -> list[Finding]:
    """Check each row's full equality before its IoU against kept representatives.

    Only groups with several rows require column access. IoU intermediates are
    linear in one image/task group; no image-by-image or full NxN matrix is built.
    """
    issues: list[Finding] = []
    column_arrays = None
    columns = list(frame.columns)
    box_offsets = [columns.index(column) for column in BOX_COLUMNS]
    shape_offset = columns.index("instance_shape") if "instance_shape" in frame else None
    for group in groups:
        if len(group) <= 1:
            continue
        if column_arrays is None:
            column_arrays = [frame[column].to_numpy(copy=False) for column in frame.columns]
        positions = sorted(group)
        offsets = frame.index.get_indexer(pd.Index(positions))
        seen: dict[tuple[Hashable, ...], int] = {}
        retained = np.empty((len(group), 4), dtype=np.float64)
        retained_positions: list[int] = []
        for position, raw_offset in zip(positions, offsets, strict=True):
            offset = int(raw_offset)
            try:
                key: tuple[Hashable, ...] | None = tuple(_canonical(column[offset]) for column in column_arrays)
                hash(key)
            except (TypeError, ValueError, RecursionError) as error:
                key = None
                issues.append(
                    Finding(
                        code="exact_comparison_unavailable",
                        severity="warning",
                        row_position=position,
                        message=(
                            f"Exact-row comparison skipped for an opaque "
                            f"or cyclic cell: {error}. "
                            "Original values are preserved; box IoU is still checked."
                        ),
                    )
                )
            representative = seen.get(key) if key is not None else None
            if representative is not None:
                issues.append(
                    Finding(
                        code="duplicate_row",
                        message="Later full-row duplicate.",
                        row_position=position,
                        related_rows=(representative,),
                    )
                )
                continue
            shape = column_arrays[shape_offset][offset] if shape_offset is not None else None
            if isinstance(shape, str) and shape == "deleted":
                if key is not None:
                    seen[key] = position
                continue
            raw_box = [column_arrays[column][offset] for column in box_offsets]
            # Valid negative/deleted annotations have no box. Their exact-row
            # duplicates were handled above, without synthesizing detections.
            if any(_canonical(value) is _NULL or value == "" for value in raw_box):
                if key is not None:
                    seen[key] = position
                continue
            box = np.asarray(raw_box, dtype=np.float64)
            overlap = _overlap(box, retained, retained_positions, iou_threshold)
            if overlap is None:
                if key is not None:
                    seen[key] = position
                retained[len(retained_positions)] = box
                retained_positions.append(position)
            else:
                representative, iou = overlap
                issues.append(
                    Finding(
                        code="high_iou",
                        message="Later box overlaps a retained annotation.",
                        row_position=position,
                        columns=BOX_COLUMNS,
                        related_rows=(representative,),
                        iou=iou,
                    )
                )
    return issues


def group_rows(frame: pd.DataFrame) -> tuple[list[tuple[int, ...]], list[Finding]]:
    """Group positional rows by image and optional historical task identity."""
    groups: dict[tuple[str, int | None], list[int]] = defaultdict(list)
    scope_states: dict[str, set[bool]] = defaultdict(set)
    tasks: Sequence[object] = frame["task_id"].tolist() if "task_id" in frame else [None] * len(frame)
    for position, (name, task) in enumerate(zip(frame["image_name"], tasks, strict=True)):
        # Unidentifiable rows cannot be joined to a known image by guesswork.
        key = name if isinstance(name, str) and name else f"\x00unidentified:{position}"
        task_id = nonnegative_id(task) if number(task) is not None else None
        groups[key, task_id].append(position)
        scope_states[key].add(task_id is not None)
    mixed = sum(len(states) > 1 for states in scope_states.values())
    issues = []
    if mixed:
        issues.append(
            Finding(
                code="unscoped_task",
                severity="warning",
                columns=("task_id",),
                message=(f"{mixed} image(s) mix task IDs and missing IDs; unscoped rows stay separate."),
            )
        )
    return [tuple(rows) for rows in groups.values()], issues


def _kind(label: object, shape: object) -> str:
    if shape == "deleted":
        return "deleted"
    return "none" if is_missing(label) else "box"


# Keep the independent ownership checks together to report every conflicting endpoint.
def identity_issues(
    frame: pd.DataFrame,
    groups: list[tuple[int, ...]],
    profile: Profile,
    resolved_paths: Mapping[int, str],
) -> list[Finding]:
    """Check image, split and resolved-path ownership across eligible rows."""
    issues: list[Finding] = []
    # Values used in consistency checks have already passed individual schema checks.
    positions_to_group = {position: index for index, rows in enumerate(groups) for position in rows}
    columns = ("image_name", "image_path", "split", "instance_label", "instance_shape")
    name_paths: dict[object, tuple[str, int]] = {}
    name_splits: dict[object, tuple[object, int]] = {}
    paths: dict[str, tuple[str, int]] = {}
    kinds: dict[int, tuple[str, int]] = {}

    def conflict(code: str, positions: tuple[int, int], column: str, message: str) -> None:
        for position, other in (positions, positions[::-1]):
            issues.append(
                Finding(
                    code=code,
                    message=message,
                    row_position=position,
                    columns=(column,),
                    related_rows=(other,),
                )
            )

    for raw in frame.reindex(columns=columns).itertuples(index=True, name=None):
        position, name, _image_path, split, label, shape = raw
        pos = int(position)
        image_name = cast("str", name)
        group = positions_to_group[pos]
        kind = _kind(label, None if is_missing(shape) else shape)
        previous_kind = kinds.setdefault(group, (kind, pos))
        if previous_kind[0] != kind:
            conflict(
                "mixed_image_kinds",
                (previous_kind[1], pos),
                "instance_label",
                "The image/task mixes annotations, empty-image or deleted records.",
            )
        resolved = resolved_paths.get(pos)
        # cveta2 historical tasks may carry different assignments; training
        # ownership is global.
        owner_key: object = image_name if profile == "clearml-yolo" else group
        if resolved is not None:
            name_path = name_paths.setdefault(owner_key, (resolved, pos))
            if name_path[0] != resolved:
                conflict(
                    "path_conflict",
                    (name_path[1], pos),
                    "image_path",
                    "One image has conflicting local paths.",
                )
        if not is_missing(split):
            name_split = name_splits.setdefault(owner_key, (split, pos))
            if name_split[0] != split:
                conflict(
                    "split_conflict",
                    (name_split[1], pos),
                    "split",
                    "One image belongs to multiple splits.",
                )
        if resolved is not None:
            path_owner = paths.setdefault(resolved, (image_name, pos))
            if path_owner[0] != image_name:
                conflict(
                    "path_conflict",
                    (path_owner[1], pos),
                    "image_path",
                    "One canonical image path belongs to multiple image names.",
                )
    return issues


def _training_dimension_issues(
    position: int,
    group: int,
    declarations: tuple[tuple[float | None, float | None], ...],
    measured: tuple[int, int] | None,
    owners: dict[tuple[int, int], tuple[float, int]],
) -> list[Finding]:
    """Constrain each axis independently, including unpaired declarations."""
    issues: list[Finding] = []
    for axis, columns in enumerate((("image_width", "width"), ("image_height", "height"))):
        values = [value for pair in declarations if (value := pair[axis]) is not None]
        if not values:
            continue
        if len(set(values)) > 1:
            issues.append(
                Finding(
                    code="dimension_conflict",
                    row_position=position,
                    columns=columns,
                    message="Alternative declarations of the same image dimension disagree.",
                )
            )
        owner = owners.setdefault((group, axis), (values[0], position))
        if owner[0] != values[0]:
            for current, other in ((position, owner[1]), (owner[1], position)):
                issues.append(
                    Finding(
                        code="dimension_conflict",
                        row_position=current,
                        columns=columns,
                        related_rows=(other,),
                        message="Rows for the image declare different dimensions.",
                    )
                )
        if measured is not None and any(value != measured[axis] for value in values):
            issues.append(
                Finding(
                    code="image_dimension_mismatch",
                    row_position=position,
                    columns=columns,
                    message=f"Declared image dimension disagrees with measured size {measured}.",
                )
            )
    return issues


# One pass reconciles both declared axes and measured bounds without coercing cells.
def bounds_issues(
    frame: pd.DataFrame,
    groups: list[tuple[int, ...]],
    sizes: dict[int, tuple[int, int]],
    profile: Profile,
) -> tuple[list[Finding], bool, bool, dict[int, tuple[float, float]]]:
    """Compare declared and measured dimensions and locate repairable overflows."""
    issues: list[Finding] = []
    axis_owners: dict[tuple[int, int], tuple[float, int]] = {}
    effective_sizes: dict[int, tuple[float, float]] = {}
    positions_to_group = {position: index for index, rows in enumerate(groups) for position in rows}
    owners: dict[int, tuple[tuple[float, float], int]] = {}
    columns = (
        *BOX_COLUMNS,
        "instance_label",
        "instance_shape",
        "image_width",
        "image_height",
        "width",
        "height",
        "rotation",
    )
    checked = False
    unchecked = 0
    rotated = 0
    for values in frame.reindex(columns=columns).itertuples(index=True, name=None):
        position, x1, y1, x2, y2, label, shape, iw, ih, width, height, rotation = values
        pos = int(position)
        if not is_missing(shape) and shape == "deleted":
            continue
        declarations = ((number(iw), number(ih)), (number(width), number(height)))
        dimensions = [(w, h) for w, h in declarations if w is not None and h is not None]
        if profile == "clearml-yolo":
            issues.extend(
                _training_dimension_issues(pos, positions_to_group[pos], declarations, sizes.get(pos), axis_owners)
            )
        if profile == "cveta2" and len(set(dimensions)) > 1:
            issues.append(
                Finding(
                    code="dimension_conflict",
                    row_position=pos,
                    message="The supplied dimension column pairs disagree.",
                )
            )
        declared = dimensions[0] if dimensions else None
        if profile == "cveta2" and declared is not None:
            owner = owners.setdefault(positions_to_group[pos], (declared, pos))
            if owner[0] != declared:
                for current, other in ((pos, owner[1]), (owner[1], pos)):
                    issues.append(
                        Finding(
                            code="dimension_conflict",
                            row_position=current,
                            related_rows=(other,),
                            message="Image/task dimensions disagree.",
                        )
                    )
        measured = sizes.get(pos)
        if profile == "cveta2" and measured is not None and any(d != measured for d in dimensions):
            issues.append(
                Finding(
                    code="image_dimension_mismatch",
                    row_position=pos,
                    message=(f"Declared image dimensions disagree with measured size {measured}."),
                )
            )
        effective = measured if measured is not None else declared
        if is_missing(label):
            continue
        if number(rotation) not in (None, 0):
            rotated += 1
        if effective is None:
            unchecked += 1
            continue
        effective_sizes[pos] = effective
        checked = True
        coords = (number(x1), number(y1), number(x2), number(y2))
        if all(value is not None for value in coords):
            left, top, right, bottom = cast("tuple[float, float, float, float]", coords)
            if left < 0 or top < 0 or right > effective[0] or bottom > effective[1]:
                issues.append(
                    Finding(
                        code="out_of_bounds",
                        row_position=pos,
                        columns=tuple(BOX_COLUMNS),
                        message=(
                            f"Box extends outside image bounds 0..{effective[0]:g} "
                            f"x "
                            f"0..{effective[1]:g}; image/task is rejected."
                        ),
                    )
                )
    if unchecked:
        issues.append(
            Finding(
                code="bounds_unchecked",
                severity="warning",
                message=f"Upper image bounds unavailable for {unchecked} box(es); "
                "supply dimensions or enable image inspection.",
            )
        )
    if rotated:
        issues.append(
            Finding(
                code="rotation_ignored",
                severity="warning",
                columns=("rotation",),
                message=(f"IoU uses stored axis-aligned coordinates for {rotated} rotated box(es)."),
            )
        )
    return issues, checked, bool(unchecked), effective_sizes


def class_groups(frame: pd.DataFrame, groups: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Partition images by their accepted label values, without class remapping."""
    result: list[tuple[int, ...]] = []
    for group in groups:
        if len(group) <= 1:
            result.append(group)
            continue
        classes: dict[object, list[int]] = defaultdict(list)
        for position in group:
            label = frame.loc[position, "instance_label"]
            classes[None if is_missing(label) else label].append(position)
        result.extend(tuple(rows) for rows in classes.values())
    return result
