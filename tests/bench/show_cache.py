#!/usr/bin/env python3

"""
show_cache.py --- seeded benchmark shows, built once per key and cached on disk

A seeded cap show takes about ten minutes to build, so each built show is cached under
E8S_BENCH_CACHE (default ~/.cache/e8s-bench), one gzip file per show, named by a hash of the
seed, the size, the e8s version and the generator source. A file whose key, digest or size does
not match raises StaleCacheError instead of being used or rebuilt; delete the folder to clear
the cache. Library edits that change what the generator builds without changing the e8s
version are not detected: clear the cache after them.

Contains:
    CACHE_ENV: names the environment variable that moves the cache folder
    Size: a benchmark show's spots and sets
    Size.label(): returns the size as `<spots>x<sets>`
    StaleCacheError: a cached show file that does not match its key, digest or size
    cache_dir(): returns the cache folder E8S_BENCH_CACHE names, or the default
    cached_show(): returns the seeded show of a size, built once and cached on disk
"""

import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from e8s import __version__
from e8s.show.models import Show
from tests.fixtures import generators
from tests.fixtures.generators import seeded_show

CACHE_ENV = "E8S_BENCH_CACHE"
DEFAULT_CACHE = Path.home() / ".cache" / "e8s-bench"
CACHE_COMPRESSLEVEL = 1


@dataclass(frozen=True)
class Size:
    """Names a benchmark show's size.

    Attributes:
        spots: Spots in the show.
        sets: Sets in the show.
    """

    spots: int
    sets: int

    @property
    def label(self) -> str:
        """Returns the size as `<spots>x<sets>`."""
        return f"{self.spots}x{self.sets}"


class StaleCacheError(RuntimeError):
    """Reports a cached show file whose key, digest or size does not match what was asked for."""


def cache_dir() -> Path:
    """Returns the cache folder E8S_BENCH_CACHE names, or ~/.cache/e8s-bench."""
    return Path(os.environ.get(CACHE_ENV, DEFAULT_CACHE))


def _cache_key(seed: int, size: Size) -> str:
    source = Path(generators.__file__).read_bytes()
    body = {
        "seed": seed,
        "spots": size.spots,
        "sets": size.sets,
        "e8s": __version__,
        "generator": hashlib.sha256(source).hexdigest(),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _write_cache(path: Path, key: str, show: Show) -> None:
    body = json.dumps(show.to_json()).encode()
    header = json.dumps({"key": key, "sha256": hashlib.sha256(body).hexdigest()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(header + b"\n" + body, compresslevel=CACHE_COMPRESSLEVEL))
    temp.replace(path)


def _read_cache(path: Path, key: str) -> Show:
    header, _, body = gzip.decompress(path.read_bytes()).partition(b"\n")
    stored = json.loads(header)
    if stored.get("key") != key or stored.get("sha256") != hashlib.sha256(body).hexdigest():
        raise StaleCacheError(f"{path} does not match its key or digest; delete {path.parent}")
    return Show.from_json(json.loads(body))


def cached_show(seed: int, size: Size, folder: Path) -> Show:
    """Returns the seeded show of a size, built once per key and cached on disk.

    Args:
        seed: Seed passed to seeded_show.
        size: Spots and sets of the show.
        folder: Folder holding the cached shows.

    Returns:
        show: `seeded_show(seed, size.spots, size.sets)`.
    """
    key = _cache_key(seed, size)
    path = folder / f"seeded-{seed}-{size.label}-{key[:16]}.json.gz"
    if path.exists():
        show = _read_cache(path, key)
    else:
        show = seeded_show(seed, size.spots, size.sets)
        _write_cache(path, key, show)
    if (len(show.cast.spots), len(show.sets)) != (size.spots, size.sets):
        raise StaleCacheError(f"{path} holds a show of another size; delete {path.parent}")
    return show
