"""Write test vectors from the Python reference for the Go cross-check test.

Fixed seed: these are labelled test vectors, not security-relevant randomness.
    python experiments/polynomial_proof/scripts/make_vectors.py
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from reference import Q_32, Q_SMALL, bounds, witness  # noqa: E402


def main() -> None:
    rng = random.Random(4410)
    cases = []
    for q in (Q_SMALL, Q_32):
        for n in (1, 2, 4, 8, 16, 32):
            for kind in ("random", "max"):
                if kind == "random":
                    a = [rng.randrange(q) for _ in range(n)]
                    b = [rng.randrange(q) for _ in range(n)]
                else:
                    a = b = [q - 1] * n
                c, quot = witness(a, b, q)
                bd = bounds(n, q)
                cases.append({"n": n, "q": str(q), "kind": kind,
                              "a": [str(x) for x in a], "b": [str(x) for x in b],
                              "c": [str(x) for x in c], "quot": [str(x) for x in quot],
                              "offset": str(bd.offset), "quot_bits": bd.quot_bits,
                              "coeff_bits": bd.coeff_bits, "max_rhs": str(bd.max_rhs)})
    cases.append({"n": 2, "q": "17", "kind": "lecture-example",
                  "a": ["1", "2"], "b": ["3", "1"], "c": [str(x) for x in witness([1, 2], [3, 1], 17)[0]],
                  "quot": [str(x) for x in witness([1, 2], [3, 1], 17)[1]],
                  "offset": str(bounds(2, 17).offset), "quot_bits": bounds(2, 17).quot_bits,
                  "coeff_bits": bounds(2, 17).coeff_bits, "max_rhs": str(bounds(2, 17).max_rhs)})
    out = HERE / "circuits" / "testdata" / "vectors.json"
    out.write_text(json.dumps(cases, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main()
