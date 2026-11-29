#!/usr/bin/env python3

"""
show_cache.py --- seeded benchmark shows, built once per key and cached on disk

A seeded cap show takes about ten minutes to build, so each built show is cached under
E8S_BENCH_CACHE (default ~/.cache/e8s-bench), one gzip file per show. The file is named by a
hash of the seed, the size, the e8s version, the generator source and the content of every
e8s/**/*.py file, so any library or generator edit misses the cache and rebuilds. The compiled
core extension is not hashed: clear the cache after changing it alone. A file whose key, digest
or size does not match, or that cannot be read back, raises StaleCacheError instead of being
used or rebuilt; delete the folder to clear the cache.

Contains:
    CACHE_ENV: names the environment variable that moves the cache folder
    Size: a benchmark show's spots and sets
    Size.label: the size as `<spots>x<sets>`
    StaleCacheError: a cached show file that does not match its key, digest or size
    cache_dir(): returns the cache folder E8S_BENCH_CACHE names, or the default
    cache_path(): returns the file a seeded show of a size is cached in
    cached_show(): returns the seeded show of a size, built once and cached on disk
"""

import gzip
import hashlib
import json
import os
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import e8s
from e8s import __version__
from e8s.core.errors import E8sError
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


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _cache_key(seed: int, size: Size) -> str:
    source = Path(generators.__file__).read_bytes()
    body = {
        "seed": seed,
        "spots": size.spots,
        "sets": size.sets,
        "e8s": __version__,
        "generator": hashlib.sha256(source).hexdigest(),
        "library": _tree_digest(Path(e8s.__file__).parent),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _write_cache(path: Path, key: str, show: Show) -> None:
    body = json.dumps(show.to_json()).encode()
    header = json.dumps({"key": key, "sha256": hashlib.sha256(body).hexdigest()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = gzip.compress(header + b"\n" + body, compresslevel=CACHE_COMPRESSLEVEL)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp.write(payload)
    Path(temp.name).replace(path)


def _stale(path: Path, why: str) -> StaleCacheError:
    return StaleCacheError(f"{path} {why}; delete {path.parent}")


def _read_cache(path: Path, key: str) -> Show:
    try:
        header, _, body = gzip.decompress(path.read_bytes()).partition(b"\n")
        stored = json.loads(header)
    except (OSError, EOFError, zlib.error, ValueError) as error:
        raise _stale(path, "cannot be read") from error
    if not isinstance(stored, dict) or stored.get("key") != key:
        raise _stale(path, "does not match its key")
    if stored.get("sha256") != hashlib.sha256(body).hexdigest():
        raise _stale(path, "does not match its digest")
    try:
        return Show.from_json(json.loads(body))
    except (ValueError, E8sError) as error:
        raise _stale(path, "does not decode to a show") from error


def cache_path(seed: int, size: Size, folder: Path) -> Path:
    """Returns the file the seeded show of a size is cached in under `folder`."""
    key = _cache_key(seed, size)
    return folder / f"seeded-{seed}-{size.label}-{key[:16]}.json.gz"


def cached_show(seed: int, size: Size, folder: Path) -> Show:
    """Returns the seeded show of a size, built once per key and cached on disk.

    On a miss the built show is written and read back, so every run times a show decoded from
    the same file, never the freshly built objects.

    Args:
        seed: Seed passed to seeded_show.
        size: Spots and sets of the show.
        folder: Folder holding the cached shows.

    Returns:
        show: `seeded_show(seed, size.spots, size.sets)`, as read from the cache file.
    """
    key = _cache_key(seed, size)
    path = cache_path(seed, size, folder)
    if not path.exists():
        _write_cache(path, key, seeded_show(seed, size.spots, size.sets))
    show = _read_cache(path, key)
    if (len(show.cast.spots), len(show.sets)) != (size.spots, size.sets):
        raise _stale(path, "holds a show of another size")
    return show
