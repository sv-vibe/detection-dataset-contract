"""One-to-one image identities in published or training datasets."""

from pathlib import PurePath

from .errors import ContractError


class ImageOwners:
    """Track one split per image and one image per resolved path in input order."""

    def __init__(self) -> None:
        self._names: dict[str, tuple[PurePath, str]] = {}
        self._paths: dict[PurePath, str] = {}

    def claim(self, name: str, path: PurePath, split: str, number: int) -> None:
        old_path, old_split = self._names.setdefault(name, (path, split))
        if old_path != path:
            raise ContractError(
                f"CSV row {number}: conflicting path or split for {name!r}: "
                f"image name {name!r} refers to both {old_path} and {path}"
            )
        if old_split != split:
            raise ContractError(
                f"CSV row {number}: conflicting path or split for {name!r}: "
                f"image {name!r} belongs to both split {old_split!r} and {split!r}"
            )
        owner = self._paths.setdefault(path, name)
        if owner != name:
            raise ContractError(f"CSV row {number}: canonical path {path} identifies both {owner!r} and {name!r}")


def publication_identity(name: str, path: PurePath, label: str, number: int) -> None:
    """Check the final identity after resolving aliases and applying class history."""
    if path.name != name:
        raise ContractError(f"CSV row {number}: image_name {name!r} differs from basename {path.name!r}")
    if label == "background":
        raise ContractError(f"CSV row {number}: reserved label 'background'")
