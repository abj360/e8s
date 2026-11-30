"""
decoded_sizes.py --- estimates how many bytes a decoded show document keeps alive

A decoded document holds frozen models whose Python objects take several times the JSON they
were parsed from. The estimate multiplies the stored bytes a decode parsed (the document and
the documents read with it, such as a set's role documents) by a factor measured with
tracemalloc for each kind of document, rounded up, so the estimate errs high:

    kind      6 x 20   300 x 60   5,000 x 60   factor
    sets      5.49     5.19       5.15         5.5
    forms     6.83     5.25       3.89         7.0
    paths     4.46     4.10       4.08         4.5
    others    small documents, not measured     7.0

Against tracemalloc, a whole show's estimate is 66 MiB for 61 MiB at 300 x 60 and 1,103 MiB
for 1,004 MiB at 5,000 x 60 (8 to 10% high). A decode whose source did not record the bytes it
parsed gets no estimate.

Contains:
    DECODED_FACTORS: decoded bytes per stored byte, by document file name
    OTHER_FACTOR: decoded bytes per stored byte for any other document
    decoded_bytes(): estimates the bytes a decoded document keeps alive from its stored size
    decoded_size(): estimates them for the documents a source parsed for one decode
"""

import math
from collections.abc import Iterable

from e8s.show.document_paths import FORMS_NAME, PATHS_NAME, SET_DOC_NAME
from e8s.show.document_sources import Source

DECODED_FACTORS = {SET_DOC_NAME: 5.5, FORMS_NAME: 7.0, PATHS_NAME: 4.5}
OTHER_FACTOR = 7.0


def decoded_bytes(path: str, stored: int) -> int:
    """Estimates the bytes a decoded document keeps alive from the stored bytes it was read from.

    Args:
        path: Stored path of the document the decode is cached under.
        stored: Stored bytes the decode parsed.

    Returns:
        estimate: The stored bytes times the factor for the document's kind, rounded up.

    >>> decoded_bytes("/sets/1/set.json", 1000), decoded_bytes("/show/sheet.json", 1000)
    (5500, 7000)
    """
    factor = DECODED_FACTORS.get(path.rsplit("/", 1)[-1], OTHER_FACTOR)
    return math.ceil(stored * factor)


def decoded_size(source: Source, path: str, also: Iterable[str] = ()) -> int | None:
    """Estimates the bytes a decode of `path` and the `also` documents keeps alive.

    Args:
        source: The source the decode parsed its documents from.
        path: Stored path of the document the decode is cached under.
        also: Other documents the decode read.

    Returns:
        estimate: The estimate, or None when the source did not record a size it parsed.

    >>> from e8s.show.document_sources import raw_source
    >>> source = raw_source({"/sets/1/set.json": b"{}"})
    >>> decoded_size(source, "/sets/1/set.json")
    >>> _ = source.load("/sets/1/set.json")
    >>> decoded_size(source, "/sets/1/set.json")
    11
    """
    sizes = [source.size(p) for p in (path, *also)]
    if any(size is None for size in sizes):
        return None
    return decoded_bytes(path, sum(size for size in sizes if size is not None))
