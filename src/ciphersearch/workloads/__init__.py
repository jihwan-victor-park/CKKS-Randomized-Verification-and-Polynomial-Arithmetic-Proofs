"""Everyday AI workloads: synthetic personal data with labels, plus FiQA for research.

Everything here is SYNTHETIC and generated from a seed. No real account, inbox, calendar,
bank or employer system is read. Names of people and organizations are invented.

Two kinds of task, kept apart on purpose:
  * semantic retrieval  (email, agent memory, meeting notes, investment research):
                        ranked by embedding similarity, scored with nDCG/recall vs labels
  * structured queries  (calendar conflicts, preparation, subscriptions, transport,
                        reimbursement): answered exactly with SQLite, scored as sets
"""

from .synthetic import (generate_calendar, generate_emails, generate_memory,
                        generate_transactions)
from .structured import PersonalDatabase

__all__ = ["generate_emails", "generate_memory", "generate_calendar", "generate_transactions",
           "PersonalDatabase"]
