"""Exceptions kept independent of pandas and remote SDKs."""


class ContractError(ValueError):
    """An inventory, format version or CSV record violates the wire contract."""
