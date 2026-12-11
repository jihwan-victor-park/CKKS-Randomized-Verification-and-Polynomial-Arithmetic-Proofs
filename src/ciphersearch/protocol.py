"""Wire format: one JSON header followed by raw binary blobs.

    [4-byte big-endian header length][JSON header][blob 0][blob 1]...

The header lists blob lengths. Nothing is pickled, so a malicious peer cannot make the
other side execute code by sending a crafted message.
"""

from __future__ import annotations

import json
import struct
import urllib.error
import urllib.request

MAX_MESSAGE = 4 << 30


def pack(meta: dict, blobs: list[bytes] = ()) -> bytes:
    header = json.dumps({"meta": meta, "blobs": [len(b) for b in blobs]}).encode()
    return struct.pack(">I", len(header)) + header + b"".join(blobs)


def unpack(data: bytes) -> tuple[dict, list[bytes]]:
    if len(data) < 4:
        raise ValueError("truncated message")
    (n,) = struct.unpack(">I", data[:4])
    header = json.loads(data[4 : 4 + n])
    blobs, pos = [], 4 + n
    for size in header["blobs"]:
        if not isinstance(size, int) or size < 0 or pos + size > len(data):
            raise ValueError("bad blob length")
        blobs.append(data[pos : pos + size])
        pos += size
    return header["meta"], blobs


def post(url: str, meta: dict, blobs: list[bytes] = ()) -> tuple[dict, list[bytes]]:
    request = urllib.request.Request(url, data=pack(meta, blobs), method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return unpack(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"server refused: {e.read().decode(errors='replace')}") from None
