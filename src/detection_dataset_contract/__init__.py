"""Shared detection dataset contracts. File access belongs to the calling application."""

from .columns import BOX_COLUMNS, CVETA_COLUMNS, PREDICTION_COLUMNS, REQUIRED_COLUMNS, SPLITS, Split
from .errors import ContractError
from .inventory import SCHEMA_VERSION, Inventory, classify_inventory, validate_bundle_version
from .published import PublishedDataset, PublishedRow, read_published_csv, validate_rows
from .training import published_schema

__all__ = [
    "BOX_COLUMNS",
    "CVETA_COLUMNS",
    "PREDICTION_COLUMNS",
    "REQUIRED_COLUMNS",
    "SCHEMA_VERSION",
    "SPLITS",
    "ContractError",
    "Inventory",
    "PublishedDataset",
    "PublishedRow",
    "Split",
    "classify_inventory",
    "published_schema",
    "read_published_csv",
    "validate_bundle_version",
    "validate_rows",
]
