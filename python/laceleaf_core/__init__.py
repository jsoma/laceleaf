"""Python access to the shared Rust core through its C interface."""

from laceleaf_core._ffi import Core, CoreError

__all__ = ["Core", "CoreError"]
