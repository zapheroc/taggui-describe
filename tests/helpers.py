"""
Test-only helpers (never imported by the app).

The image factories always create real, decodable files (the app's load and
pHash paths decode them), and the "distinct" images use random pixels: the
database is keyed by content hash, so byte-identical images from different
tests (or from a prior run) would silently share a record and no-op.
"""
import os
from pathlib import Path

from PIL import Image as PilImage


def make_image(path: Path, *, random: bool = True, size=(64, 48),
               color=(200, 30, 60), image_format: str = 'PNG') -> Path:
    """Create a real image file at `path`.

    `random` (the default) fills the pixels with `os.urandom` bytes so every
    file has unique content; otherwise a solid color.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if random:
        image = PilImage.frombytes('RGB', size,
                                   os.urandom(size[0] * size[1] * 3))
    else:
        image = PilImage.new('RGB', size, color)
    image.save(path, format=image_format)
    return path


def make_duplicate(source: Path, destination: Path) -> Path:
    """A byte-identical copy of `source` at `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())
    return destination
