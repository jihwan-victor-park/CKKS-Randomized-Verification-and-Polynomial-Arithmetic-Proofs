"""Fixed-size record layout for PIR.

Every record becomes one payload of exactly the same length:

    [4-byte length n][n bytes of content][zero padding up to record_bytes]

so the response size does not depend on which record was fetched. The content used here is
an authenticated record: the committed DocumentRecord, the document text and its Merkle
membership proof, each length-prefixed. The client verifies it against the pinned manifest,
so a server that returns the wrong record, or garbage, is detected.

Layout as a matrix: payload i is cut into L slots of `bytes_per_slot` bytes, and records are
packed into columns. The server holds A with A[j, c] = slot j of column c, and PIR computes
A · e_c for the client's column c.
"""

from __future__ import annotations

import json
import struct

import numpy as np

from ..commitments import DocumentRecord, MembershipProof
from ..commitments.serialization import field


def encode_payload(record: DocumentRecord, text: str, proof: MembershipProof) -> bytes:
    return (field(json.dumps(record.to_dict(), sort_keys=True).encode())
            + field(text.encode("utf-8")) + field(proof.encode()))


def decode_payload(data: bytes) -> tuple[DocumentRecord, str, MembershipProof]:
    parts, pos = [], 0
    for _ in range(3):
        if pos + 4 > len(data):
            raise ValueError("truncated payload")
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        if pos + 4 + n > len(data):
            raise ValueError("bad field length")
        parts.append(data[pos + 4 : pos + 4 + n])
        pos += 4 + n
    if pos != len(data):
        raise ValueError("trailing bytes in payload")
    record = DocumentRecord.from_dict(json.loads(parts[0]))
    return record, parts[1].decode("utf-8"), MembershipProof.decode(parts[2])


class PirDatabase:
    """M payloads padded to one size, packed into columns of at most R slots.

    Small records are packed several to a column (records_per_column = R // slots_per_record),
    which divides the server's work by that factor. PIR then retrieves a whole column; the
    client keeps its own record and discards its neighbours (the database is public).
    """

    def __init__(self, payloads: list[bytes], bytes_per_slot: int, row_slots: int = 4096,
                 record_bytes: int | None = None, pack: bool = True) -> None:
        if not payloads:
            raise ValueError("empty database")
        longest = max(len(p) for p in payloads) + 4
        self.record_bytes = record_bytes or longest
        if self.record_bytes < longest:
            raise ValueError(f"record_bytes {self.record_bytes} < longest payload {longest}")
        self.bytes_per_slot = bytes_per_slot
        self.slots_per_record = -(-self.record_bytes // bytes_per_slot)
        self.num_records = len(payloads)
        self.records_per_column = max(1, row_slots // self.slots_per_record) if pack else 1
        self.num_columns = -(-self.num_records // self.records_per_column)
        self.column_slots = self.records_per_column * self.slots_per_record
        width = self.slots_per_record * bytes_per_slot
        padded = np.zeros((self.num_columns * self.records_per_column, width), dtype=np.uint8)
        for i, p in enumerate(payloads):
            framed = struct.pack(">I", len(p)) + p
            padded[i, : len(framed)] = np.frombuffer(framed, dtype=np.uint8)
        # big-endian bytes -> one integer per slot; records of a column are concatenated
        chunks = padded.reshape(len(padded), self.slots_per_record, bytes_per_slot).astype(np.int64)
        weights = 256 ** np.arange(bytes_per_slot - 1, -1, -1, dtype=np.int64)
        per_record = chunks @ weights  # (records, slots_per_record)
        self.slots = per_record.reshape(self.num_columns, self.column_slots)

    def locate(self, index: int) -> tuple[int, int]:
        """(column, first slot of the record inside the column)."""
        column, position = divmod(index, self.records_per_column)
        return column, position * self.slots_per_record

    def stored_payload_bytes(self) -> int:
        return self.num_columns * self.column_slots * self.bytes_per_slot


def slots_to_payload(values: np.ndarray, bytes_per_slot: int) -> bytes:
    values = np.asarray(values, dtype=np.int64)
    if values.min() < 0 or values.max() >= 256 ** bytes_per_slot:
        raise ValueError("slot value out of range: decryption produced garbage")
    shifts = 8 * np.arange(bytes_per_slot - 1, -1, -1, dtype=np.int64)
    raw = ((values[:, None] >> shifts) & 0xFF).astype(np.uint8).tobytes()
    (n,) = struct.unpack(">I", raw[:4])
    if 4 + n > len(raw):
        raise ValueError("decoded length exceeds the record size")
    if any(raw[4 + n :]):
        raise ValueError("non-zero padding")
    return raw[4 : 4 + n]
