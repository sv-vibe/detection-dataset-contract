"""Recognize complete inventories before downloading any annotation files."""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal
from urllib.parse import urlsplit

from .errors import ContractError

SCHEMA_VERSION = 1
DEFINITION_VERSION = 2
SNAPSHOT_VERSION = 4
ROOT_FILES = ("dataset.yaml", "snapshot.yaml", "tasks.csv", "classes.yaml", "dataset.csv")
PARTITION_ARCHIVES = (
    "extended/obsolete.csv.tar.gz",
    "extended/in_progress.csv.tar.gz",
    "extended/deleted.csv.tar.gz",
)
RAW_ARCHIVE = "extended/raw.csv.tar.gz"
_TASK_ARCHIVE = re.compile(r"extended/\.tasks/task_([1-9][0-9]*)\.csv\.tar\.gz")
_SOURCE_ARCHIVE = re.compile(r"extended/sources/source_(0|[1-9][0-9]*)\.csv\.tar\.gz")

Inventory = Literal["csv", "managed", "upload", "managed_v2"]
SOURCES_ARCHIVE = "sources.tar.gz"
LEGACY_FILES = ("dataset.csv", "dataset.yaml", "tasks.yaml")
UPLOAD_FILES = (*LEGACY_FILES, SOURCES_ARCHIVE)
_INVENTORIES: dict[frozenset[str], Inventory] = {
    frozenset({"dataset.csv"}): "csv",
    frozenset(LEGACY_FILES): "managed",
    frozenset(UPLOAD_FILES): "upload",
}


def source_archive(index: int) -> str:
    return f"extended/sources/source_{index}.csv.tar.gz"


def archive_task_id(relative: str) -> str | None:
    match = _TASK_ARCHIVE.fullmatch(relative)
    return match[1] if match else None


def is_source_archive(relative: str) -> bool:
    return _SOURCE_ARCHIVE.fullmatch(relative) is not None


def archive_member_name(relative: str) -> str:
    """Allow only the documented single-member archive paths."""
    if (
        relative not in (*PARTITION_ARCHIVES, RAW_ARCHIVE)
        and archive_task_id(relative) is None
        and not is_source_archive(relative)
    ):
        raise ContractError("snapshot.yaml: invalid path in extended.archives.")
    return relative.rsplit("/", 1)[-1].removesuffix(".tar.gz")


def managed_paths(archives: Sequence[str], *, source_count: int, raw: bool, save_tasks: bool) -> tuple[str, ...]:
    """Validate portable layout rules common to local generations and ClearML versions."""
    selected = set(archives)
    if len(archives) != len(selected):
        raise ContractError("snapshot.yaml: duplicate path in extended.archives.")
    for relative in archives:
        archive_member_name(relative)
    originals = {path for path in selected if is_source_archive(path)}
    if originals and originals != {source_archive(i) for i in range(source_count)}:
        raise ContractError("snapshot.yaml: source archives must correspond to the entire source inventory.")
    missing = [relative for relative in PARTITION_ARCHIVES if relative not in selected]
    if missing:
        raise ContractError(f"snapshot.yaml: missing required partition archive {', '.join(missing)}.")
    if (RAW_ARCHIVE in selected) != raw:
        raise ContractError("snapshot.yaml: extended.raw and the declaration of extended/raw.csv.tar.gz disagree.")
    if not save_tasks and any(archive_task_id(path) for path in archives):
        raise ContractError("snapshot.yaml: per-task archives require extended.save_tasks.")
    return (*ROOT_FILES, *archives)


def classify_inventory(names: Iterable[str]) -> Inventory:
    """Reject duplicate, missing, nested or unexpected files before fetching metadata."""
    entries = tuple(names)
    inventory = frozenset(entries)
    if len(entries) == len(inventory):
        if legacy := _INVENTORIES.get(inventory):
            return legacy
        if inventory.issuperset((*ROOT_FILES, *PARTITION_ARCHIVES)):
            for name in inventory.difference(ROOT_FILES):
                archive_member_name(name)
            return "managed_v2"
    raise ContractError(f"Unsupported dataset inventory: {sorted(entries)!r}")


def exact_object_uri(value: object) -> bool:
    """A portable S3 source names one object without credentials or URL parameters."""
    if not isinstance(value, str) or not value.startswith("s3://") or "?" in value or "#" in value:
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(
        parts.hostname
        and parts.netloc == parts.hostname
        and parts.path
        and not parts.path.endswith("/")
        and ":" not in value.removeprefix("s3://").rpartition("@")[0]
    )


def _require_version(record: object, version: int, format_name: str | None = None) -> Mapping[str, object]:
    if (
        not isinstance(record, Mapping)
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != version
    ):
        raise ContractError(f"Missing or unsupported dataset schema_version (expected {version})")
    if format_name and record.get("format") != format_name:
        raise ContractError(f"Expected {format_name} metadata")
    return record


def validate_bundle_version(
    metadata: object, *, inventory: Inventory = "managed", snapshot: object = None, names: Iterable[str] = ()
) -> None:
    """Check the version for the selected layout and bind a v2 listing to its snapshot."""
    if inventory in ("managed", "upload"):
        _require_version(metadata, SCHEMA_VERSION)
        return
    if inventory != "managed_v2":
        raise ContractError("Expected a bundle inventory")
    metadata = _require_version(metadata, DEFINITION_VERSION, "cveta2-managed")
    snapshot = _require_version(snapshot, SNAPSHOT_VERSION, "cveta2-managed-snapshot")
    sources = snapshot.get("sources")
    declarations = metadata.get("sources")
    if (
        not isinstance(sources, list)
        or not sources
        or not isinstance(declarations, list)
        or len(declarations) != len(sources)
    ):
        raise ContractError("Missing or inconsistent managed sources")
    identities: set[tuple[str, int | str]] = set()
    for declared, observed in zip(declarations, sources, strict=True):
        if not isinstance(declared, Mapping) or not isinstance(observed, Mapping):
            raise ContractError("Invalid managed source")
        kind = declared.get("type")
        if kind == "cvat-project":
            key = "project_id"
            value = declared.get(key)
            if type(value) is not int or value <= 0:
                raise ContractError("Invalid managed project_id")
        elif kind == "s3-csv":
            key = "uri"
            value = declared.get(key)
            if not exact_object_uri(value):
                raise ContractError("Invalid managed source URI")
        else:
            raise ContractError("Invalid managed source type")
        if kind != observed.get("type") or type(value) is not type(observed.get(key)) or value != observed[key]:
            raise ContractError("Managed sources disagree with snapshot.yaml")
        identity = kind, value
        if identity in identities:
            raise ContractError("Duplicate managed source")
        identities.add(identity)
    extended = snapshot.get("extended")
    if not isinstance(extended, Mapping):
        raise ContractError("Missing snapshot.yaml extended declaration")
    paths = extended.get("archives")
    raw, save_tasks = extended.get("raw"), extended.get("save_tasks")
    if (
        not isinstance(paths, list)
        or not all(isinstance(item, str) for item in paths)
        or type(raw) is not bool
        or type(save_tasks) is not bool
    ):
        raise ContractError("Invalid snapshot.yaml extended declaration")
    expected = managed_paths(paths, source_count=len(sources), raw=raw, save_tasks=save_tasks)
    if sorted(names) != sorted(expected):
        raise ContractError("ClearML inventory differs from the archives declared in snapshot.yaml")
