"""Single-server private information retrieval (PIR) over exact BFV arithmetic.

After encrypted search, the client knows which documents it wants. Fetching them by index
tells the server which ones they are. PIR fetches record i without the server learning i:
the client sends an encrypted one-hot selection vector, and the server, which must touch
every record, returns an encryption of record i only.

Why BFV and not CKKS: a record is bytes and must come back bit-exact. CKKS is approximate
by design; BFV computes exactly modulo the plaintext modulus t.
"""

from .bfv import BfvParams
from .database import PirDatabase, decode_payload, encode_payload
from .protocol import PirClient, PirServer

__all__ = ["BfvParams", "PirDatabase", "PirClient", "PirServer", "encode_payload",
           "decode_payload"]
