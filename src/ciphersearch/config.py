"""Configuration: CKKS parameters and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CkksParams:
    """CKKS parameters. Defaults give depth 2 at 128-bit classical security.

    `modulus_bits` lists the bit sizes of the RNS primes. The LAST one is SEAL's
    "special prime": it is used only inside key switching (rotation), so a fresh
    ciphertext carries `len(modulus_bits) - 1` primes.
    """

    ring_dimension: int = 8192
    modulus_bits: tuple[int, ...] = (60, 40, 40, 60)
    scale_bits: int = 40

    @property
    def slots(self) -> int:
        return self.ring_dimension // 2

    @property
    def scale(self) -> float:
        return 2.0**self.scale_bits

    def to_dict(self) -> dict:
        return {
            "ring_dimension": self.ring_dimension,
            "modulus_bits": list(self.modulus_bits),
            "scale_bits": self.scale_bits,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CkksParams":
        return cls(int(d["ring_dimension"]), tuple(int(b) for b in d["modulus_bits"]),
                   int(d["scale_bits"]))


def load_config(path: str | Path) -> dict:
    """Load a YAML config; `cfg["ckks"]` is returned as CkksParams."""
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["ckks"] = CkksParams.from_dict(cfg["ckks"])
    return cfg
