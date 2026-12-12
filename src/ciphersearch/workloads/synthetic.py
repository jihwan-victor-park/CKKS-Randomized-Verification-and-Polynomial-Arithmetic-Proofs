"""Seeded generators for synthetic personal data: email, agent memory, calendar, finance.

Design goals and their limits (stated in the paper):
  * Labels come from the generator: each semantic document belongs to a "group" (an email
    thread, a project, a preference category...), and a query is relevant to every document
    of its group. Ground truth is therefore exact, but the text is template-based and less
    varied than real mail. Retrieval scores on it are NOT comparable to real-world numbers.
  * Queries are phrased differently from documents ("upcoming interview" vs "your onsite is
    scheduled"), and fillers reuse the same names and companies (job alerts, newsletters), so
    retrieval is not a pure keyword match. Measured quality is reported, not assumed.
  * Everything is invented. Organization names are fictional; any resemblance is accidental.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from ..datasets import RetrievalDataset

USER = "Victor"
TODAY = date(2026, 11, 16)  # fixed "today" so that "tomorrow" and date ranges are reproducible

FIRST = """Aisha Ben Carmen Daniel Elena Farid Grace Hiro Ines Jonah Kavya Liam Maya Nikolai
Olivia Priya Quentin Rosa Samir Tessa Umar Vera Wen Ximena Yusuf Zoe Andre Bianca Chen Dmitri
Esther Felix Gabriela Hamza Isla Jae""".split()
LAST = """Abara Brennan Castillo Dubois Eriksen Fontaine Guerrero Haddad Iyer Jansen Kowalski
Lindqvist Moreau Nakamura Okafor Petrov Quinlan Rahman Santos Tanaka Ueda Varga Whitfield Xu
Yamada Zielinski Achebe Bauer Cohen Delgado""".split()
COMPANIES = """Halcyon Labs|Brightwater Capital|Quillfeather Analytics|Northgate Robotics|Larkspur
Health|Ironbark Systems|Bluefin Logistics|Copperline Energy|Meridian Bay Partners|Tidewell
Software|Granite Peak Ventures|Sablewood Media|Kestrel Biotech|Orchard Lane Foods|Silverpine
Security|Driftwood Games|Cobaltrail Semiconductors|Amberfield Insurance|Westbrook Mobility|Juniper
Forge|Lumen Ridge AI|Harborview Credit|Fernhollow Retail|Stonecrest Materials|Vantage Mill
Research|Riverbend Payments|Aldergrove Cloud|Saltmarsh Climate|Cedarline Bank|Pinecrest
Devices""".replace("\n", " ").split("|")
COMPANIES = [c.strip() for c in COMPANIES]
ROLES = ["machine learning engineer", "investment analyst", "product manager", "data scientist",
         "software engineering intern", "research assistant", "venture associate",
         "quantitative researcher"]
STAGES = ["phone screen", "technical interview", "final-round onsite", "case interview",
          "partner conversation"]
FOCUS = ["system design", "a take-home modeling exercise", "a market sizing case",
         "past projects", "probability questions", "a portfolio company deep dive"]
PROJECTS = """Atlas Beacon Cascade Driftline Ember Falcon Garnet Helios Isthmus Juno Keystone
Lantern Monsoon Nimbus Obsidian Polaris Quarry Redwood Sierra Tundra Umbra Vesper Willow Zephyr
Aurora Basalt Comet Dune Equinox Fjord""".split()
DELIVERABLES = ["report", "slide deck", "model refresh", "data migration", "grant proposal",
                "launch plan"]
TOPICS = ["budget review", "hiring plan", "Q3 roadmap", "fundraising strategy",
          "customer onboarding", "data pipeline redesign", "pricing experiment",
          "board preparation", "security audit", "vendor selection", "research agenda",
          "office move"]
COURSES = ["Distributed Systems", "Corporate Finance", "Applied Statistics",
           "Machine Learning Theory", "Cryptography", "Behavioral Economics",
           "Financial Accounting", "Operating Systems"]
CITIES = ["Boston", "Chicago", "Austin", "Seattle", "Denver", "Atlanta", "Toronto", "Miami",
          "San Diego", "Philadelphia", "Nashville", "Portland"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TIMES = ["9:00 AM", "10:30 AM", "1:00 PM", "2:30 PM", "4:00 PM"]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _date(rng: random.Random, start: date = date(2026, 1, 5), days: int = 330) -> date:
    return start + timedelta(days=rng.randrange(days))


@dataclass
class SemanticCorpus:
    """Documents with group labels and queries that target one group each."""

    name: str
    doc_ids: list[str] = field(default_factory=list)
    doc_texts: list[str] = field(default_factory=list)
    doc_groups: list[str] = field(default_factory=list)  # "" = filler, relevant to nothing
    queries: list[dict] = field(default_factory=list)    # {id, text, group, family}

    def add(self, text: str, group: str) -> None:
        self.doc_ids.append(f"{self.name}-{len(self.doc_ids):05d}")
        self.doc_texts.append(text)
        self.doc_groups.append(group)

    def subset(self, size: int, seed: int) -> "SemanticCorpus":
        """Nested sub-corpus: whole groups plus fillers, in the same proportion as the full one.

        Whole groups are kept so that every kept query still has all its relevant documents.
        Picking the first groups of a fixed shuffled order makes smaller subsets nested in
        larger ones, which lets every size reuse the same embeddings.
        """
        if size >= len(self.doc_ids):
            return self
        rng = random.Random(seed)
        members: dict[str, list[int]] = {}
        fillers = []
        for i, g in enumerate(self.doc_groups):
            (members.setdefault(g, []) if g else fillers).append(i)
        groups = sorted(members)
        rng.shuffle(groups)
        rng.shuffle(fillers)
        target_grouped = round(size * (1 - len(fillers) / len(self.doc_ids)))
        keep, kept_groups = [], set()
        for g in groups:
            if len(keep) + len(members[g]) > target_grouped:
                continue
            keep += members[g]
            kept_groups.add(g)
        keep += fillers[: size - len(keep)]
        keep.sort()
        out = SemanticCorpus(self.name)
        out.doc_ids = [self.doc_ids[i] for i in keep]
        out.doc_texts = [self.doc_texts[i] for i in keep]
        out.doc_groups = [self.doc_groups[i] for i in keep]
        out.queries = [q for q in self.queries if q["group"] in kept_groups]
        out.source_rows = keep  # rows of the full corpus, to slice its embeddings
        return out

    def qrels(self) -> dict[str, dict[str, int]]:
        by_group: dict[str, list[str]] = {}
        for doc_id, g in zip(self.doc_ids, self.doc_groups):
            if g:
                by_group.setdefault(g, []).append(doc_id)
        return {q["id"]: {d: 1 for d in by_group[q["group"]]} for q in self.queries}

    def to_retrieval_dataset(self) -> RetrievalDataset:
        return RetrievalDataset(self.doc_ids, self.doc_texts, [q["id"] for q in self.queries],
                                [q["text"] for q in self.queries], self.qrels())

    def to_dict(self) -> dict:
        return {"name": self.name, "doc_ids": self.doc_ids, "doc_texts": self.doc_texts,
                "doc_groups": self.doc_groups, "queries": self.queries}

    @classmethod
    def from_dict(cls, d: dict) -> "SemanticCorpus":
        return cls(d["name"], d["doc_ids"], d["doc_texts"], d["doc_groups"], d["queries"])


# --- email -----------------------------------------------------------------------------------

def _email(subject: str, sender: str, when: date, body: str) -> str:
    return f"Subject: {subject}\nFrom: {sender}\nDate: {when.isoformat()}\n\n{body}"


def _interview_thread(rng, company):
    role, stage, person = rng.choice(ROLES), rng.choice(STAGES), _person(rng)
    day, day2, time, focus = rng.choice(DAYS), rng.choice(DAYS), rng.choice(TIMES), rng.choice(FOCUS)
    sender = f"{person} <recruiting@{company.split()[0].lower()}.example>"
    templates = [
        (f"Interview invitation: {role} at {company}",
         f"Hi {USER}, thank you for applying to the {role} role at {company}. The hiring team "
         f"would like to invite you to a {stage}. Please send your availability for next week."),
        (f"{company} | scheduling your {stage}",
         f"We have reserved {day} at {time} for your {stage} with {person}, who leads the team. "
         f"A calendar invitation with the video link will follow shortly."),
        (f"Logistics for {day}",
         f"Here is the agenda for your visit: a working session, a discussion with two team "
         f"members, and lunch. Please check in at the front desk ten minutes early."),
        (f"How to prepare for your conversation with {company}",
         f"To help you prepare, the {stage} will focus on {focus}. Bring questions about the "
         f"team's current work; there is no need to prepare slides."),
        (f"Re: {role} interview",
         f"Thanks again for speaking with us. {person} enjoyed the discussion and we expect to "
         f"share next steps within a week."),
        (f"Reschedule request: {company}",
         f"Unfortunately {person} has a conflict. Could we move your {stage} to {day2} at the "
         f"same time? Apologies for the change."),
    ]
    picked = rng.sample(templates, rng.randint(3, 5))
    start = _date(rng)
    emails = [_email(s, sender, start + timedelta(days=2 * i), b) for i, (s, b) in enumerate(picked)]
    queries = [f"Find emails about my upcoming interview with {company}",
               f"When is my {stage} with {company} and what should I prepare?",
               f"Show me the scheduling details for the {company} {role} position"]
    return emails, queries


def _project_thread(rng, project):
    deliverable, person, deadline = rng.choice(DELIVERABLES), _person(rng), rng.choice(DAYS)
    sender = f"{person} <{person.split()[0].lower()}@team.example>"
    templates = [
        (f"{project} {deliverable} due {deadline}",
         f"Reminder that the first draft of the {project} {deliverable} is due {deadline}. "
         f"Please upload your sections to the shared folder before then."),
        (f"Re: {project} timeline",
         f"Would it be possible to move the {project} deadline by two days? The upstream data "
         f"refresh is running late and I would rather not submit partial numbers."),
        (f"{project} status update",
         f"Status on {project}: the {deliverable} is roughly seventy percent complete. The main "
         f"remaining risk is the review step, which needs at least a full day."),
        (f"Final reminder: {project}",
         f"This is the last reminder before the {project} {deliverable} goes out on {deadline}. "
         f"Anything not in the folder by noon will be left out."),
        (f"Comments on the {project} draft",
         f"I read through the {project} draft. The structure works; section three needs "
         f"clearer numbers before we send it."),
    ]
    picked = rng.sample(templates, rng.randint(3, 5))
    start = _date(rng)
    emails = [_email(s, sender, start + timedelta(days=i), b) for i, (s, b) in enumerate(picked)]
    queries = [f"Retrieve messages about the {project} project deadline",
               f"When is the {project} {deliverable} due?",
               f"Has anyone asked to push back the {project} schedule?"]
    return emails, queries


def _meeting_thread(rng, topic, person):
    day = rng.choice(DAYS)
    sender = f"{person} <{person.split()[0].lower()}@partners.example>"
    action = rng.choice(["collect vendor quotes", "draft the summary memo", "update the forecast",
                         "schedule interviews", "review the contract", "clean the dataset"])
    templates = [
        (f"Notes from our {topic} meeting",
         f"Thanks for joining the {topic} discussion on {day}. We agreed to revisit the numbers "
         f"next week, and I will {action}."),
        (f"Following up: {topic}",
         f"As discussed on {day}, attached is the spreadsheet we reviewed during the {topic} "
         f"session. Let me know if anything looks off."),
        (f"Re: action items from {day}",
         f"Quick recap of who owns what after the {topic} meeting: I will {action}; you offered "
         f"to check the open questions with the rest of the group."),
        (f"Next steps on {topic}",
         f"Before our next conversation about the {topic}, could you send the two options we "
         f"compared? I would like to circulate them."),
    ]
    picked = rng.sample(templates, rng.randint(2, 4))
    start = _date(rng)
    emails = [_email(s, sender, start + timedelta(days=i), b) for i, (s, b) in enumerate(picked)]
    queries = [f"Find correspondence after my {topic} meeting with {person}",
               f"What did {person} and I agree to do after discussing the {topic}?"]
    return emails, queries


def _course_thread(rng, course, number):
    staff = _person(rng)
    sender = f"{staff} <ta@{course.split()[0].lower()}.university.example>"
    templates = [
        (f"{course}: problem set {number} released",
         f"Problem set {number} for {course} is now posted. It is due in ten days and covers the "
         f"last two weeks of lectures."),
        (f"{course} office hours moved",
         f"This week's office hours for problem set {number} move to Thursday afternoon because "
         f"of the guest lecture."),
        (f"Clarification on problem set {number}",
         f"Several students asked about question two of problem set {number}. You may assume the "
         f"inputs are sorted."),
        (f"{course}: extension policy for set {number}",
         f"Extensions for problem set {number} require an email before the deadline; late days "
         f"apply automatically otherwise."),
    ]
    picked = rng.sample(templates, rng.randint(2, 4))
    start = _date(rng)
    emails = [_email(s, sender, start + timedelta(days=i), b) for i, (s, b) in enumerate(picked)]
    queries = [f"Emails about problem set {number} for {course}",
               f"Is there anything I should know about the {course} assignment number {number}?"]
    return emails, queries


def _trip_thread(rng, city, month):
    when = date(2026, month, rng.randint(1, 24))
    templates = [
        (f"Your flight to {city} is confirmed",
         f"Booking confirmed: outbound to {city} on {when.isoformat()}, returning three days "
         f"later. Seat selection is open 24 hours before departure."),
        (f"Reservation confirmation, {city}",
         f"Your hotel reservation in downtown {city} is confirmed for three nights starting "
         f"{when.isoformat()}. Breakfast is included."),
        (f"Itinerary for your {city} trip",
         f"Attached is the full itinerary for {city}: flights, hotel, and the conference "
         f"registration desk hours."),
    ]
    sender = "Travel desk <bookings@travel.example>"
    emails = [_email(s, sender, when - timedelta(days=10 - i), b) for i, (s, b) in enumerate(templates)]
    queries = [f"Find my booking confirmations for the {city} trip",
               f"Where am I staying in {city} and when do I fly?"]
    return emails, queries


def _filler_email(rng) -> str:
    company, role, person = rng.choice(COMPANIES), rng.choice(ROLES), _person(rng)
    project, topic, city = rng.choice(PROJECTS), rng.choice(TOPICS), rng.choice(CITIES)
    when = _date(rng)
    options = [  # several reuse names from real threads on purpose: hard negatives
        (f"New roles matching your profile", "Job alerts <alerts@jobs.example>",
         f"{company} is hiring a {role}. Applications close at the end of the month. Similar "
         f"openings: {rng.choice(ROLES)} at {rng.choice(COMPANIES)}."),
        (f"{company} quarterly update", f"{company} <news@updates.example>",
         f"This quarter {company} expanded its {rng.choice(['research', 'sales', 'platform'])} "
         f"team and opened an office in {city}."),
        ("Your order has shipped", "Store <orders@shop.example>",
         f"Your order of {rng.choice(['a desk lamp', 'running shoes', 'a phone case', 'books'])} "
         f"has shipped and should arrive in three to five days."),
        ("Dinner on Friday?", f"{person} <{person.split()[0].lower()}@mail.example>",
         f"Are you free for dinner on Friday? I found a new place near {city} Street."),
        ("New sign-in to your account", "Security <no-reply@accounts.example>",
         "We noticed a new sign-in from a browser on macOS. If this was you, no action is needed."),
        (f"Weekly digest: {topic}", "Digest <digest@newsletter.example>",
         f"This week's reading list includes three articles on {topic} and an interview with "
         f"{person}."),
        (f"Webinar: lessons from project {project}", "Events <events@community.example>",
         f"Join us for a public webinar about how a team ran project {project}. Registration "
         f"is free."),
        ("Limited-time offer", "Deals <deals@promo.example>",
         f"Save twenty percent on flights to {city} this weekend only."),
    ]
    subject, sender, body = rng.choice(options)
    return _email(subject, sender, when, body)


def generate_emails(num_emails: int = 10_000, seed: int = 4410, filler_share: float = 0.7,
                    queries_per_family: int | None = None) -> SemanticCorpus:
    rng = random.Random(seed)
    corpus = SemanticCorpus("email")
    keys: list[tuple] = (
        [("interview", c) for c in COMPANIES] + [("project", p) for p in PROJECTS]
        + [("meeting", t, f"{f} {l}") for t in TOPICS for f in FIRST[:20] for l in LAST[:3]]
        + [("course", c, n) for c in COURSES for n in range(1, 11)]
        + [("trip", c, m) for c in CITIES for m in range(1, 12)])
    rng.shuffle(keys)
    makers = {"interview": _interview_thread, "project": _project_thread,
              "meeting": _meeting_thread, "course": _course_thread, "trip": _trip_thread}
    threads = []
    budget = round(num_emails * (1 - filler_share))
    used = 0
    for key in keys:
        if used >= budget:
            break
        emails, queries = makers[key[0]](rng, *key[1:])
        emails = emails[: budget - used] if used + len(emails) > budget else emails
        threads.append((key, emails, queries))
        used += len(emails)
    docs = [(e, "|".join(map(str, key))) for key, emails, _ in threads for e in emails]
    docs += [(_filler_email(rng), "") for _ in range(num_emails - len(docs))]
    rng.shuffle(docs)
    for text, group in docs:
        corpus.add(text, group)
    per_family: dict[str, int] = {}
    for key, emails, queries in threads:  # one query per thread (optionally capped per family)
        family = key[0]
        if len(emails) < 2 or (queries_per_family is not None
                               and per_family.get(family, 0) >= queries_per_family):
            continue
        per_family[family] = per_family.get(family, 0) + 1
        corpus.queries.append({"id": f"email-q{len(corpus.queries):03d}", "family": family,
                               "group": "|".join(map(str, key)), "text": rng.choice(queries)})
    return corpus


# --- agent memory and meeting notes ----------------------------------------------------------

PREFERENCES = {
    "flights": ["an aisle seat", "morning departures", "no red-eye flights",
                "carry-on only when the trip is under four days"],
    "meetings": ["meetings before noon", "25-minute meetings instead of 30",
                 "a written agenda sent the day before", "no meetings on Friday afternoons"],
    "writing": ["short paragraphs and plain language", "bullet points for action items",
                "numbers stated with their source", "no exclamation marks in emails"],
    "food": ["vegetarian options at team dinners", "no peanuts", "coffee without sugar",
             "quiet restaurants for client lunches"],
    "research": ["primary sources over news summaries", "charts with labelled axes",
                 "a one-paragraph summary before details", "SEC filings over press releases"],
    "notifications": ["a single daily digest", "alerts only for deadlines within 48 hours",
                      "no weekend notifications", "calendar reminders 15 minutes before"],
}
ROUTINES = {
    "weekly report": "compile the weekly progress report from the project tracker and send it "
                     "to the team on Friday",
    "rent payment": "pay rent through the bank portal on the first business day of the month",
    "expense filing": "upload receipts and file the expense report within five days of a trip",
    "newsletter review": "skim industry newsletters on Monday morning and save three items",
    "portfolio check": "review the watchlist and note material news every Wednesday",
    "lab meeting prep": "prepare two slides of results before every Thursday lab meeting",
}


def generate_memory(num_notes: int = 2_000, seed: int = 4411, filler_share: float = 0.5,
                    queries_per_family: int | None = None) -> SemanticCorpus:
    rng = random.Random(seed)
    corpus = SemanticCorpus("memory")
    groups: list[tuple[str, list[str], list[str]]] = []
    for project in PROJECTS:
        person = _person(rng)
        decisions = [f"use the smaller dataset for the first {project} milestone",
                     f"postpone the {project} dashboard until the data is cleaned",
                     f"ask {person} to own the {project} evaluation",
                     f"present {project} results at the next all-hands",
                     f"switch {project} storage to the shared bucket"]
        notes = [f"Discussed {project} with {person} on {_date(rng).isoformat()}: we decided to "
                 f"{d}." for d in rng.sample(decisions, rng.randint(2, 4))]
        groups.append((f"project|{project}", notes,
                       [f"What did we previously decide about the {project} project?",
                        f"Retrieve earlier discussions about {project}"]))
    for category, prefs in PREFERENCES.items():
        notes = [f"Preference noted ({category}): the user prefers {p}." for p in prefs]
        groups.append((f"preference|{category}", notes,
                       [f"What are my preferences for {category}?",
                        f"Remind me how I like {category} handled"]))
    for task, how in ROUTINES.items():
        notes = [f"Recurring task, {task}: {how}.",
                 f"Last time the {task} took about {rng.randint(15, 90)} minutes; the checklist "
                 f"is in the notes folder."]
        groups.append((f"routine|{task}", notes,
                       [f"How do I usually handle the {task}?",
                        f"Find information relevant to my recurring {task}"]))
    for f in FIRST:
        person = f"{f} {rng.choice(LAST)}"
        items = rng.sample(["send the revised deck", "share the cleaned dataset",
                            "introduce them to the hiring manager", "review their draft memo",
                            "return the signed form", "follow up on the term sheet questions"],
                           rng.randint(2, 3))
        notes = [f"Commitment: told {person} I would {it} by {rng.choice(DAYS)}." for it in items]
        groups.append((f"commitment|{person}", notes,
                       [f"What did I promise {person}?",
                        f"Which commitments do I have outstanding with {person}?"]))
    for series in calendar_series(seed):  # meeting notes linked to calendar series
        notes = [f"Meeting notes, {series['title']} ({d.isoformat()}): "
                 f"{rng.choice(['reviewed open action items', 'agreed on next milestones', 'went through the latest numbers', 'flagged two risks for next week'])} "
                 f"regarding {series['topic']}." for d in series["past_dates"]]
        groups.append((f"series|{series['title']}", notes,
                       [f"Previous notes for my upcoming {series['title']}",
                        f"What happened in earlier sessions of {series['title']}?"]))
    rng.shuffle(groups)
    grouped = [(n, g) for g, notes, _ in groups for n in notes]
    total_grouped = len(grouped)
    num_filler = max(num_notes - total_grouped, round(total_grouped * filler_share / (1 - filler_share)))
    fillers = [(_filler_note(rng), "") for _ in range(num_filler)]
    docs = grouped + fillers
    docs = docs[:num_notes] if len(docs) > num_notes else docs
    rng.shuffle(docs)
    for text, group in docs:
        corpus.add(text, group)
    present = set(corpus.doc_groups)
    per_family: dict[str, int] = {}
    for group, notes, queries in groups:
        family = group.split("|")[0]
        if group not in present or (queries_per_family is not None
                                    and per_family.get(family, 0) >= queries_per_family):
            continue
        per_family[family] = per_family.get(family, 0) + 1
        corpus.queries.append({"id": f"memory-q{len(corpus.queries):03d}", "family": family,
                               "group": group, "text": rng.choice(queries)})
    return corpus


def _filler_note(rng) -> str:
    topic, project, company = rng.choice(TOPICS), rng.choice(PROJECTS), rng.choice(COMPANIES)
    return rng.choice([
        f"Bookmarked an article about {topic} to read later.",
        f"Idea: a small tool to summarize {topic} threads automatically.",
        f"Saw a public talk mentioning a project called {project}; unrelated to ours.",
        f"{company} published a blog post on {topic}; might be useful background.",
        f"Grocery list: oats, spinach, {rng.choice(['lemons', 'rice', 'tofu', 'apples'])}.",
        f"Reminder to call the dentist about the {rng.choice(DAYS)} appointment.",
        f"Book recommendation from {_person(rng)}: a history of {topic}.",
    ])


# --- calendar --------------------------------------------------------------------------------

def calendar_series(seed: int = 4412) -> list[dict]:
    """Recurring meeting series. Shared by the calendar and the meeting notes in memory."""
    rng = random.Random(seed)
    series = []
    for i, topic in enumerate(TOPICS[:10]):
        person = f"{FIRST[i]} {LAST[i]}"
        weekday = i % 5
        past = [TODAY - timedelta(days=7 * w + ((TODAY.weekday() - weekday) % 7)) for w in range(1, 4)]
        series.append({"title": f"weekly sync with {person}", "topic": topic, "person": person,
                       "weekday": weekday, "hour": 9 + (i % 7), "past_dates": sorted(past)})
    return series


def generate_calendar(seed: int = 4412, weeks: int = 4) -> list[dict]:
    """Events over a window around TODAY. Fields: id, title, start, end, kind, needs_prep."""
    rng = random.Random(seed)
    events = []

    def add(title, start: datetime, minutes: int, kind: str, needs_prep: bool):
        events.append({"id": f"ev-{len(events):04d}", "title": title, "kind": kind,
                       "start": start.isoformat(timespec="minutes"),
                       "end": (start + timedelta(minutes=minutes)).isoformat(timespec="minutes"),
                       "needs_prep": needs_prep})

    first = TODAY - timedelta(days=TODAY.weekday())
    for s in calendar_series(seed):
        for w in range(weeks):
            day = first + timedelta(days=7 * w + s["weekday"])
            add(s["title"], datetime.combine(day, datetime.min.time()) + timedelta(hours=s["hour"]),
                30, "series", False)
    for w in range(weeks):
        for d in range(5):
            day = first + timedelta(days=7 * w + d)
            for _ in range(rng.randint(1, 3)):
                kind = rng.choice(["interview", "presentation", "exam", "lunch", "call", "focus"])
                title = {"interview": f"{rng.choice(STAGES)} with {rng.choice(COMPANIES)}",
                         "presentation": f"present {rng.choice(PROJECTS)} results",
                         "exam": f"{rng.choice(COURSES)} midterm",
                         "lunch": f"lunch with {_person(rng)}",
                         "call": f"call with {_person(rng)}",
                         "focus": "focus time"}[kind]
                hour = rng.choice([8, 9, 10, 11, 13, 14, 15, 16])
                minute = rng.choice([0, 15, 30])
                start = datetime.combine(day, datetime.min.time()) + timedelta(hours=hour, minutes=minute)
                add(title, start, rng.choice([30, 45, 60, 90]), kind,
                    kind in ("interview", "presentation", "exam"))
    events.sort(key=lambda e: e["start"])
    return events


# --- finance ---------------------------------------------------------------------------------

SUBSCRIPTIONS = {"Streamly Video": 15.49, "CloudBox Storage": 2.99, "FitPulse Gym": 39.00,
                 "Tunewave Music": 10.99, "NewsDaily Digital": 8.00, "CodeShelf Pro": 19.00}
BILLS = {"Riverside Apartments": 2150.00, "Brightline Electric": 0.0, "Mobile One": 55.00}
MERCHANTS = {
    "transport": ["Zoomride", "Metro Card Reload", "Shellby Fuel", "Downtown Parking", "Citybike"],
    "groceries": ["Green Basket Market", "Corner Grocer", "FreshField Foods"],
    "dining": ["Blue Door Cafe", "Noodle Bar 88", "Harvest Table", "Daily Grind Coffee"],
    "shopping": ["Pageturner Books", "Gadget Hub", "Thread & Co"],
}
CATEGORY_OF = {m: c for c, ms in MERCHANTS.items() for m in ms}
CATEGORY_OF.update({m: "subscription" for m in SUBSCRIPTIONS})
CATEGORY_OF.update({"Riverside Apartments": "housing", "Brightline Electric": "utilities",
                    "Mobile One": "utilities"})


def generate_transactions(seed: int = 4413, months: int = 12, trips: int = 3) -> dict:
    """Transactions plus ground truth for the three finance tasks."""
    rng = random.Random(seed)
    tx = []
    start = date(TODAY.year - 1, TODAY.month, 1)

    def add(day: date, merchant: str, amount: float, category: str, memo: str = "", trip=None):
        tx.append({"id": f"tx-{len(tx):05d}", "date": day.isoformat(), "merchant": merchant,
                   "amount": round(amount, 2), "category": category, "memo": memo,
                   "trip": trip})

    for m in range(months):
        month_start = date(start.year + (start.month - 1 + m) // 12, (start.month - 1 + m) % 12 + 1, 1)
        for name, price in SUBSCRIPTIONS.items():
            add(month_start + timedelta(days=list(SUBSCRIPTIONS).index(name) * 3),
                name, price, "subscription", "monthly plan")
        add(month_start, "Riverside Apartments", BILLS["Riverside Apartments"], "housing", "rent")
        add(month_start + timedelta(days=14), "Brightline Electric", rng.uniform(60, 100),
            "utilities", "electric bill")
        add(month_start + timedelta(days=20), "Mobile One", BILLS["Mobile One"], "utilities",
            "phone plan")
        for _ in range(rng.randint(35, 50)):
            category = rng.choices(list(MERCHANTS), weights=[3, 3, 4, 1])[0]
            merchant = rng.choice(MERCHANTS[category])
            amount = {"transport": rng.uniform(2.5, 45), "groceries": rng.uniform(12, 140),
                      "dining": rng.uniform(4, 60), "shopping": rng.uniform(10, 200)}[category]
            add(month_start + timedelta(days=rng.randrange(28)), merchant, amount, category)
    recurring = sorted(SUBSCRIPTIONS) + ["Brightline Electric", "Mobile One", "Riverside Apartments"]
    trip_info = []
    for t in range(trips):
        city = CITIES[t]
        depart = date(start.year, start.month, 10) + timedelta(days=95 * t + 20)
        trip_id = f"trip-{t}"
        trip_info.append({"trip": trip_id, "city": city, "start": depart.isoformat(),
                          "end": (depart + timedelta(days=3)).isoformat()})
        add(depart, "SkyWays Air", rng.uniform(250, 600), "airfare", f"round trip to {city}", trip_id)
        for n in range(3):
            add(depart + timedelta(days=n), f"Harborlight Hotel {city}", rng.uniform(180, 260),
                "lodging", f"hotel night {n + 1}", trip_id)
        for n in range(4):
            add(depart + timedelta(days=n % 3), f"{city} Bistro", rng.uniform(18, 70), "dining",
                "client meal", trip_id)
        add(depart + timedelta(days=1), "Zoomride", rng.uniform(15, 40), "transport",
            f"ride in {city}", trip_id)
        # a personal purchase during the trip: NOT reimbursable, a deliberate trap
        add(depart + timedelta(days=2), "Pageturner Books", rng.uniform(10, 30), "shopping",
            f"airport bookstore, {city}")
    tx.sort(key=lambda r: (r["date"], r["id"]))
    truth = {
        "recurring_merchants": recurring,
        "transport_ids": sorted(r["id"] for r in tx if r["category"] == "transport"),
        "trips": trip_info,
        "reimbursable_ids": {t["trip"]: sorted(r["id"] for r in tx if r["trip"] == t["trip"])
                             for t in trip_info},
    }
    return {"transactions": tx, "truth": truth}
