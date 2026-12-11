"""Strict mypy fixture for the installed wheel."""

from typing import assert_type

from detection_dataset_contract import Inventory, classify_inventory

assert_type(classify_inventory(["ground_truth.csv"]), Inventory)
# Strict mypy reports an unused ignore if the installed API becomes untyped.
classify_inventory(123)  # type: ignore[arg-type]
