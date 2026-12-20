"""The two exceptions laceleaf raises or understands, and the import check that raises `missing_dependency`."""
import importlib
from typing import Any


class LaceleafError(Exception):
    """A refusal. `code` is a short stable string; the message is for people."""

    code: str
    message: str

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        self.message = message or code
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message if self.message == self.code else f"[{self.code}] {self.message}"


def import_optional(module: str, message: str) -> Any:
    """Import `module`, or raise `LaceleafError("missing_dependency", message)` when that module is not installed.

    Only the named module counts as missing: an installed package that fails to import something else keeps its error.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name not in (module, module.partition(".")[0]):
            raise
        raise LaceleafError("missing_dependency", message) from exc


class Stop(Exception):
    """Raised by a tool to end the run. Work already finished is kept."""
