"""Transparent cost model. Every output is a MODELLED estimate, not a measured bill.

Inputs are measured on this machine (single-threaded CPU milliseconds, bytes on the wire,
stored bytes) and multiplied by cited unit prices. Two assumptions matter most and are
stated wherever results are reported:
  * CPU time measured on an Apple M6 core is charged as if it were one vCPU of a cloud
    instance. Real cloud cores may be slower or faster.
  * Client energy uses an assumed active power draw; it was not measured (that needs root).

Prices (accessed 2026-12-11; see paper/references.bib for sources):
  * Server compute: AWS EC2 c7g.large on-demand, us-east-1, $0.0725/h for 2 vCPU, as listed
    by the DoiT and Holori price trackers (not checked on AWS's own page).
  * Egress: AWS data transfer out to the internet, $0.09/GB in the first 10 TB tier (secondary
    sources; the first 100 GB per month are free, which this model ignores).
  * Storage: Amazon S3 Standard, $0.023/GB-month, first 50 TB, us-east-1 (secondary sources).
  * Electricity: U.S. average residential price, 18.02 cents/kWh (EIA Short-Term Energy
    Outlook forecast for 2026).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

GB = 1e9
HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class Prices:
    server_vcpu_hour: float = 0.0725 / 2
    egress_per_gb: float = 0.09
    storage_gb_month: float = 0.023
    electricity_kwh: float = 0.1802
    client_active_watts: float = 15.0   # ASSUMPTION: one busy laptop core plus memory
    ingress_per_gb: float = 0.0         # AWS does not charge for data in

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Usage:
    """Resource use of one task (per-query) or of a one-time step."""

    server_cpu_ms: float = 0.0
    client_cpu_ms: float = 0.0
    upload_bytes: float = 0.0      # client -> provider
    download_bytes: float = 0.0    # provider -> client
    latency_ms: float = 0.0
    extra: dict = field(default_factory=dict)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.server_cpu_ms + other.server_cpu_ms, self.client_cpu_ms + other.client_cpu_ms,
                     self.upload_bytes + other.upload_bytes, self.download_bytes + other.download_bytes,
                     self.latency_ms + other.latency_ms)

    def scaled(self, k: float) -> "Usage":
        return Usage(self.server_cpu_ms * k, self.client_cpu_ms * k, self.upload_bytes * k,
                     self.download_bytes * k, self.latency_ms * k)


def cost(u: Usage, p: Prices = Prices()) -> dict[str, float]:
    """Dollar breakdown of one Usage. Provider-side and client-side kept apart."""
    server = u.server_cpu_ms / 3.6e6 * p.server_vcpu_hour
    egress = u.download_bytes / GB * p.egress_per_gb
    ingress = u.upload_bytes / GB * p.ingress_per_gb
    client_energy = u.client_cpu_ms / 3.6e6 * p.client_active_watts / 1000 * p.electricity_kwh
    return {"server_compute": server, "egress": egress, "ingress": ingress,
            "client_energy": client_energy, "total": server + egress + ingress + client_energy}


def storage_cost_per_month(stored_bytes: float, p: Prices = Prices()) -> float:
    return stored_bytes / GB * p.storage_gb_month


def resident_memory_cost_per_month(resident_bytes: float, gb_per_vcpu: float = 2.0,
                                   p: Prices = Prices()) -> float:
    """Cost of keeping a precomputed index in RAM: memory is sold with vCPUs (c7g.large:
    4 GiB for 2 vCPU), so a resident index is charged as the vCPU share it occupies."""
    return resident_bytes / (gb_per_vcpu * 2**30) * p.server_vcpu_hour * HOURS_PER_MONTH


def amortized(per_query: Usage, one_time: Usage, queries: float, p: Prices = Prices(),
              monthly_fixed: float = 0.0, months: float = 1.0) -> dict[str, float]:
    """Total over a period with `queries` queries: per-query + one-time + fixed monthly."""
    variable = cost(per_query, p)["total"] * queries
    setup = cost(one_time, p)["total"]
    fixed = monthly_fixed * months
    total = variable + setup + fixed
    return {"variable": variable, "setup": setup, "fixed": fixed, "total": total,
            "per_query": total / queries if queries else float("nan")}
