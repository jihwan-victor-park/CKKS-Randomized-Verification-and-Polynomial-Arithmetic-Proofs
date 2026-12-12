"""Structured personal tasks, answered exactly with SQLite on the device.

These tasks do not need embeddings: a calendar conflict is an interval overlap, a recurring
payment is a merchant that repeats at a regular interval. Using vector search here would
be slower and less accurate, so the benchmark keeps them structured.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

TRAVEL_CATEGORIES = ("airfare", "lodging", "dining", "transport")


class PersonalDatabase:
    """In-memory SQLite database of synthetic events and transactions. Never leaves the device."""

    def __init__(self, events: list[dict], transactions: list[dict]) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE events (id TEXT PRIMARY KEY, title TEXT, kind TEXT, "
                        "start TEXT, end TEXT, needs_prep INTEGER)")
        self.db.execute("CREATE TABLE tx (id TEXT PRIMARY KEY, date TEXT, merchant TEXT, "
                        "amount REAL, category TEXT, memo TEXT)")
        self.db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)",
                            [(e["id"], e["title"], e["kind"], e["start"], e["end"],
                              int(e["needs_prep"])) for e in events])
        self.db.executemany("INSERT INTO tx VALUES (?,?,?,?,?,?)",
                            [(t["id"], t["date"], t["merchant"], t["amount"], t["category"],
                              t["memo"]) for t in transactions])
        self.db.execute("CREATE INDEX ev_start ON events(start)")
        self.db.execute("CREATE INDEX tx_date ON tx(date)")

    # -- calendar ------------------------------------------------------------------------
    def needs_preparation(self, day: date) -> list[str]:
        """Events on `day` flagged as needing preparation (interviews, presentations, exams)."""
        rows = self.db.execute("SELECT id FROM events WHERE needs_prep = 1 AND start >= ? AND "
                               "start < ? ORDER BY start",
                               (day.isoformat(), (day + timedelta(days=1)).isoformat()))
        return [r[0] for r in rows]

    def overlapping_events(self, start: date, end: date) -> list[tuple[str, str]]:
        """Pairs of events in [start, end) whose time intervals intersect (a.start < b.end and
        b.start < a.end). Back-to-back meetings do not overlap."""
        rows = self.db.execute(
            "SELECT a.id, b.id FROM events a JOIN events b ON a.id < b.id "
            "AND a.start < b.end AND b.start < a.end "
            "WHERE a.start >= ? AND a.start < ? ORDER BY a.start, b.start",
            (start.isoformat(), end.isoformat()))
        return [(a, b) for a, b in rows]

    def upcoming(self, day: date, kind: str | None = None) -> list[dict]:
        sql = "SELECT id, title, kind, start FROM events WHERE start >= ? AND start < ?"
        args = [day.isoformat(), (day + timedelta(days=1)).isoformat()]
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        return [dict(zip(("id", "title", "kind", "start"), r)) for r in self.db.execute(sql, args)]

    # -- finance -------------------------------------------------------------------------
    def recurring_merchants(self, min_count: int = 3, tolerance: float = 0.35,
                            min_gap: int = 25, max_gap: int = 35) -> list[str]:
        """Merchants charged at least `min_count` times with every gap between consecutive
        charges in [min_gap, max_gap] days and amounts within `tolerance` of their median.

        The amount tolerance is wide on purpose: utility bills vary month to month.
        """
        out = []
        merchants = [r[0] for r in self.db.execute("SELECT DISTINCT merchant FROM tx")]
        for m in merchants:
            rows = self.db.execute("SELECT date, amount FROM tx WHERE merchant = ? ORDER BY date",
                                   (m,)).fetchall()
            if len(rows) < min_count:
                continue
            days = [date.fromisoformat(d) for d, _ in rows]
            gaps = [(b - a).days for a, b in zip(days, days[1:])]
            amounts = sorted(a for _, a in rows)
            median = amounts[len(amounts) // 2]
            if all(min_gap <= g <= max_gap for g in gaps) and all(
                    abs(a - median) <= tolerance * median for a in amounts):
                out.append(m)
        return sorted(out)

    def by_category(self, category: str, start: date | None = None, end: date | None = None) -> list[str]:
        sql, args = "SELECT id FROM tx WHERE category = ?", [category]
        if start:
            sql += " AND date >= ?"
            args.append(start.isoformat())
        if end:
            sql += " AND date <= ?"
            args.append(end.isoformat())
        return [r[0] for r in self.db.execute(sql + " ORDER BY id", args)]

    def reimbursable(self, city: str, start: date, end: date, require_city: bool = True) -> list[str]:
        """Travel-category transactions in the trip window. With `require_city`, the merchant or
        memo must also name the destination, which removes ordinary purchases made at home."""
        placeholders = ",".join("?" * len(TRAVEL_CATEGORIES))
        sql = (f"SELECT id FROM tx WHERE date >= ? AND date <= ? AND category IN ({placeholders})")
        args = [start.isoformat(), end.isoformat(), *TRAVEL_CATEGORIES]
        if require_city:
            sql += " AND (merchant LIKE ? OR memo LIKE ?)"
            args += [f"%{city}%", f"%{city}%"]
        return [r[0] for r in self.db.execute(sql + " ORDER BY id", args)]


def set_scores(predicted, truth) -> dict:
    p, t = set(predicted), set(truth)
    tp = len(p & t)
    return {"precision": tp / len(p) if p else float(not t), "recall": tp / len(t) if t else 1.0,
            "exact": p == t, "predicted": len(p), "truth": len(t)}
