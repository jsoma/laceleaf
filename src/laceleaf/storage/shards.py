"""One hex digit per level keeps a million objects in 256 leaf directories."""
from collections.abc import Iterator
from pathlib import Path


def object_path(directory: Path, name: str) -> Path:
    flat = directory / name
    if len(name) < 2 or any(c not in "0123456789abcdef" for c in name[:2]) or flat.exists() or flat.is_symlink():
        return flat
    return directory / name[0] / name[1] / name


def object_root(path: Path) -> Path:
    parent = path.parent
    if len(path.name) >= 2 and parent.name == path.name[1:2] and parent.parent.name == path.name[:1]:
        return parent.parent.parent
    return parent


def objects(directory: Path, depth: int = 0) -> Iterator[Path]:
    for item in directory.iterdir():
        if item.is_symlink() or item.is_file():
            yield item
        elif depth < 2 and len(item.name) == 1 and item.name in "0123456789abcdef" and item.is_dir():
            yield from objects(item, depth + 1)
