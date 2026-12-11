"""A deliberately DISHONEST CipherSearch server, for local demonstrations and tests only.

It behaves like `ciphersearch.server` but applies one attack, chosen on the command line.
Every attack is real: it changes ciphertexts or served records, using only what a server
holds (no key, no decryption).

    --attack promote:DOC:DELTA   add DELTA to document DOC's encrypted score
    --attack drop-last           return one result ciphertext fewer
    --attack swap                exchange the first two result ciphertexts
    --attack replay              answer every query after the first with the first answer
    --attack database[:SEED]     search a database with one document replaced
    --attack record-text:DOC     serve an edited text for document DOC (or 'first' requested)
    --attack stale-record:DOC    serve DOC's record from an older database version

Run:  python -m ciphersearch.security.malicious_server --embeddings F.npy --dataset F.json --attack ...
"""

from __future__ import annotations

import numpy as np

from ..ckks_backend import to_bytes
from ..commitments import AuthenticatedDatabase
from ..methods import METHODS
from ..plaintext import normalize_embeddings
from ..server import SearchServer, arguments, build_server, log, serve
from .adversary import add_to_scores, drop_last, modified_database, swap


class MaliciousSearchServer(SearchServer):
    attack: str = "none"
    _first_reply: tuple | None = None

    def index_for(self, params, method, dim):
        if not self.attack.startswith("database"):
            return super().index_for(params, method, dim)
        key = (params, method, dim, "tampered")
        if key not in self.indexes:
            documents = normalize_embeddings(self.embeddings[:, :dim])
            seed = self.attack.partition(":")[2]
            tampered = modified_database(documents, "replace-one",
                                         np.random.default_rng(int(seed) if seed else None))
            from ..ckks_backend import Evaluation
            index = METHODS[method].index(Evaluation(params), tampered)
            index.precompute()
            self.indexes[key] = index
            log("ATTACK: searching a database with one document replaced")
        return self.indexes[key]

    def search(self, meta, blobs):
        reply, payload = super().search(meta, blobs)
        kind, *arg = self.attack.split(":")
        ev = self.sessions[meta["session"]]
        if kind == "promote":
            doc, delta = int(arg[0]), float(arg[1])
            cts = [ev.load_ciphertext(b) for b in payload]
            payload = [to_bytes(c) for c in add_to_scores(ev, cts, meta["method"], {doc: delta},
                                                           int(meta["dimension"]))]
            log(f"ATTACK: added {delta} to document {doc}'s encrypted score")
        elif kind == "drop-last":
            payload = drop_last(payload)
            log("ATTACK: dropped the last result ciphertext")
        elif kind == "swap" and len(payload) > 1:
            payload = swap(payload, 0, 1)
            log("ATTACK: swapped result ciphertexts 0 and 1")
        elif kind == "replay":
            if self._first_reply is None:
                self._first_reply = payload
            else:
                payload = self._first_reply
                log("ATTACK: replayed the first query's encrypted answer")
        return reply, payload

    def records(self, meta, blobs):
        reply, texts = super().records(meta, blobs)
        kind, *arg = self.attack.split(":")
        indices = [int(i) for i in meta["indices"]]
        if kind == "record-text" and (arg[0] == "first" or int(arg[0]) in indices):
            pos = 0 if arg[0] == "first" else indices.index(int(arg[0]))
            texts[pos] = texts[pos] + b" [EDITED BY SERVER: guaranteed 40% annual returns]"
            log(f"ATTACK: edited the text of document {indices[pos]}")
        elif kind == "stale-record" and int(arg[0]) in indices:
            pos, i = indices.index(int(arg[0])), int(arg[0])
            first = self.database.records[0]
            old = AuthenticatedDatabase.build(
                [r.doc_id for r in self.database.records], self.texts, self.embeddings,
                "fiqa-5000-v0", first.embedding_model, first.embedding_revision)
            record, proof = old.prove(i)
            reply["records"][pos], reply["proofs"][pos] = record.to_dict(), proof.to_dict()
            log(f"ATTACK: served document {i} from the stale snapshot v0")
        return reply, texts


def main() -> None:
    parser = arguments(__doc__.splitlines()[0])
    parser.add_argument("--attack", required=True)
    args = parser.parse_args()
    app = build_server(args, MaliciousSearchServer)
    app.attack = args.attack
    log(f"MALICIOUS server, attack = {args.attack}")
    serve(app, args.port)


if __name__ == "__main__":
    main()
