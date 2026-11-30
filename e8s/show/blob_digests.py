"""
blob_digests.py --- addresses blobs by the SHA-256 of their bytes

Contains:
    blob_digest(): returns the SHA-256 hex digest blobs and assets are addressed by
"""

import hashlib


def blob_digest(data: bytes | memoryview) -> str:
    """Returns the SHA-256 hex digest blobs and assets are addressed by.

    >>> blob_digest(b"")[:12]
    'e3b0c44298fc'
    """
    return hashlib.sha256(data).hexdigest()
