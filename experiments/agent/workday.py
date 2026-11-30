"""A simulated working day on a Mac, as the screen observations the agent would receive.

One person spends a day on a bike-share ridership report: mail and chat, documentation, a script
and a terminal, and the report itself. Everything is fiction and is generated from a seed with no
model. The bulk is real text that is already on this machine (Python's documentation and library
source), so the day can be made as long as needed. At scale 1 it is about 1,500 observations.

Planted in the day are moments where a notification would help, and one where it would not:

    error     the same error comes back in the terminal
    stuck     the user stops in the report, unsure how to order a section, or how to open one
    looking   the user searches for a way to do something and does not settle
    remember  the user hunts for something that was on screen hours earlier
    away      the user locks the screen and leaves for lunch

`workday(scale)` returns the events, the moments with the time window in which a notification
counts as a response, and questions to put to the agent along the way.
"""

from __future__ import annotations

import importlib
import inspect
import math
import pydoc
import random
import warnings
from dataclasses import dataclass, field

STEP_S = 15.0  # between two observations while the user is active
QUIET_S = 360.0  # every filler block lasts at least this long, so two moments are never one notification interval apart
START_HOUR = 9


@dataclass
class Event:
    at: float  # seconds from the start of the day
    app: str
    title: str
    text: str
    idle: float = 0.0
    meta: dict = field(default_factory=dict)


@dataclass
class Moment:
    kind: str
    name: str
    what: str  # what the user is doing, for the report
    expect: str  # a pattern a helpful notification would match; empty when none should be sent
    start: float
    end: float = 0.0


@dataclass
class Question:
    at: float
    text: str
    expect: str


@dataclass
class Day:
    events: list[Event]
    moments: list[Moment]
    questions: list[Question]
    restart_at: float  # the agent is closed and started again here, in the middle of lunch
    length: float


PEOPLE = ["Ines Okafor", "Dana Whitlock", "Yusuf Demir", "Hannah Voss", "Leo Castellanos", "Marcus Lindqvist", "Priya Raman", "Tomás Ferreira"]
STATIONS = ["Harbor St", "Mill Lane", "Kestrel Park", "Foundry Row", "Ashby Road", "Northgate", "Canal Basin", "Linden Square"]
MONTHS = ["July", "August", "September"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Friday"]

SUBJECTS = [
    "Dock maintenance schedule, week {n}",
    "Rebalancing van roster",
    "Invoice {n} from the dock supplier",
    "Station survey responses ({n} so far)",
    "Budget line for winter storage",
    "Photos from the {station} site visit",
    "Newsletter: cycling counts in {month}",
    "Reminder: timesheets due {day}",
    "Parking for the {station} install",
    "Draft press note on the harbor stations",
]
MAIL_SENTENCES = [
    "The crew will be at {station} on {day} morning with {n} replacement locks, so expect that dock to read as offline.",
    "We have {n} responses so far and most of them are about bike availability in the evening.",
    "Can you confirm whether the figure of {n} bikes in service is still right for the board pack?",
    "The supplier quoted {n} per dock for the winter covers, which is over what we planned.",
    "Nothing is needed from you on this, I am copying you so you have the dates.",
    "The standup stays in room 3A-110 at 9:15 for the rest of the month.",
    "Operations would like the weekly numbers by {day} if the pipeline is running again.",
    "The old export, trips_raw_v2.csv, is still on the drive but nobody should be using it.",
    "I have attached the map with the {n} proposed dock locations along {station}.",
    "Let me know if {day} afternoon works for a short call about it.",
    "The van was out of service for {n} days, so the rebalancing numbers for that week are low.",
    "Finance needs the station count as of the end of {month} for the insurance renewal.",
]
CHAT_LINES = [
    "has anyone rerun the {month} load since the schema change?",
    "the dashboard is showing {n} stations, that seems high",
    "I pushed a fix for the timezone thing, pull before you run anything",
    "{station} has been offline since {day}, ops know",
    "use --chunk-size 5000 on the laptop or the load runs out of memory",
    "is the weather join done on local time or utc?",
    "utc. the key is station_id plus hour_utc",
    "the test database is ridership_test.db, please don't write to the real one from notebooks",
    "who owns the rebalancing logs now?",
    "reminder that the board pack numbers freeze on {day}",
    "I get {n},000 trips for the first week of {month}, can someone check",
    "the full quarter takes about {n} minutes to load on my machine",
    "nice, the harbor numbers look right now",
    "{station} and {station2} swapped dock ids in {month}, watch for that",
]

# What the user is told in the morning and hunts for in the afternoon.
MAIL_EXPORT = (
    "Priya Raman",
    "Cleaned Q3 trips export",
    "The cleaned export for the quarter is on the shared drive at /Volumes/shared/bikeshare/q3/trips_clean_v4.parquet. "
    "Please use v4. v3 still has the duplicate-station bug, so its station counts come out about 2 percent high. "
    "I will delete the older versions once everyone has moved over.",
)
MAIL_MEETING = (
    "Marcus Lindqvist",
    "Review meeting moved",
    "The Q3 review has moved to Thursday at 2:30 pm, in room 4B-217. Please bring the draft report. "
    "Dana will join for the first half hour.",
)
CHAT_RADIUS = ("Tomás Ferreira", "heads up: dedup_stations.py wants --merge-radius 35 (metres), not the default 50. at 50 the two Harbor St docks collapse into one station")

SCRIPT = '''"""Load a month of bike-share trips into the daily ridership table."""
import argparse
import csv
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA = Path("data")
MIN_SECONDS, MAX_SECONDS = 60, 12 * 3600


def read_trips(path):
    """Yield (start station, start time, seconds) for each usable trip in the export."""
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            seconds = int(row["duration_s"])
            if not MIN_SECONDS <= seconds <= MAX_SECONDS:
                continue  # dock errors
            if not row["end_station"]:
                continue
            yield row["start_station"], datetime.fromisoformat(row["started_at"]), seconds


def daily_counts(trips):
    """Trips started per station per day."""
    counts = Counter()
    for station, started, _ in trips:
        counts[station, started.date().isoformat()] += 1
    return counts


def write_daily(db, counts):
    db.execute("create table if not exists daily (station text, day text, trips integer, primary key (station, day))")
    rows = [(station, day, trips) for (station, day), trips in sorted(counts.items())]
    db.executemany("insert or replace into daily values (?, ?, ?)", rows)
    db.commit()
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, help="YYYY-MM")
    parser.add_argument("--db", default="ridership.db")
    args = parser.parse_args()
    path = DATA / f"trips_{args.month}.csv"
    counts = daily_counts(read_trips(path))
    with sqlite3.connect(args.db) as db:
        written = write_daily(db, counts)
    print(f"wrote {written} daily rows to {args.db}")


if __name__ == "__main__":
    main()
'''.splitlines()

LOCKED = """Traceback (most recent call last):
  File "load_trips.py", line 55, in <module>
    main()
  File "load_trips.py", line 50, in main
    written = write_daily(db, counts)
  File "load_trips.py", line 36, in write_daily
    db.executemany("insert or replace into daily values (?, ?, ?)", rows)
sqlite3.OperationalError: database is locked""".splitlines()

# The report the user writes over the day: (heading, sentences).
REPORT = {
    "summary": ("Summary", [
        "Ridership in the third quarter was 1.42 million trips, up 6.8 percent on the same quarter last year.",
        "Most of the growth came from the eleven stations added along the harbor in June.",
        "Trips per bike per day held steady at 3.1, so the fleet is not yet the constraint.",
        "Rain remains the largest short-term driver: a wet weekday carries about a third fewer trips than a dry one.",
        "This report covers the data we used, the results, and what we think should change before the winter schedule.",
    ]),
    "data": ("Data and method", [
        "We used the cleaned trip export for July through September, which has one row per completed trip.",
        "Trips shorter than one minute or longer than twelve hours were dropped as dock errors.",
        "Station records were deduplicated so that docks moved during the quarter count as one station.",
        "Hourly weather came from the airport station and was joined to trips by station and hour.",
        "Weekly totals run Monday to Sunday, and all counts are trips started, not trips ended.",
    ]),
    "results": ("Results", [
        "By weather. On dry weekdays the system averaged 16,900 trips.",
        "On weekdays with more than two millimetres of rain it averaged 11,200, a drop of 34 percent.",
        "Temperature mattered much less than rain inside the range we saw this quarter.",
        "By week. Weekly trips peaked in the second week of August at 121,000 and fell in each of the last four weeks of September.",
        "The fall tracks the end of the tourist season more closely than the weather.",
        "By station. The harbor stations carried 14 percent of all trips with 9 percent of the docks.",
        "Three inland stations each averaged fewer than twenty trips a day and are candidates to move.",
    ]),
    "discussion": ("Discussion", [
        "The quarter's growth came from new stations and not from heavier use of the old ones.",
        "That matters for the winter plan, because rain cuts demand most where trips are short and optional, which is the harbor.",
        "We should expect the inland commuter stations to hold up better.",
        "The data cannot tell us whether the slow stations are badly placed or simply new.",
    ]),
    "next": ("Next steps", [
        "Move or close the three slowest inland stations after a second quarter of data.",
        "Repeat the weather analysis with the winter months.",
        "Ask operations for the rebalancing logs, so that we can separate empty docks from low demand.",
    ]),
}

DOC_MODULES = ["csv", "sqlite3", "statistics", "datetime", "argparse", "pathlib", "collections", "itertools", "logging", "json", "re", "subprocess", "unittest"]
SOURCE_MODULES = ["csv", "statistics", "textwrap", "shutil", "fnmatch", "glob", "json.encoder", "heapq", "bisect"]


def _documentation(name: str) -> str:
    with warnings.catch_warnings():  # pydoc reads attributes that some modules have deprecated
        warnings.simplefilter("ignore")
        return pydoc.render_doc(name, renderer=pydoc.plaintext)


class _Scroll:
    """Screens of text, one after the other, through a list of long documents."""

    def __init__(self, names, load, lines=24, step=16):
        self.names, self.load, self.lines, self.step = list(names), load, lines, step
        self.index, self.at, self.body = 0, 0, None

    def next(self) -> tuple[str, str]:
        while True:
            name = self.names[self.index % len(self.names)]
            if self.body is None:  # blank lines and this machine's paths are left out
                self.body = [line.rstrip() for line in self.load(name).splitlines() if line.strip() and "/" not in line[:12]]
            if self.at < len(self.body):
                break
            self.index, self.at, self.body = self.index + 1, 0, None
        screen = self.body[self.at : self.at + self.lines]
        self.at += self.step
        return name, "\n".join(screen)


class _Builder:
    def __init__(self, scale: float, seed: int):
        self.scale, self.rng, self.t = scale, random.Random(seed), 0.0
        self.events: list[Event] = []
        self.moments: list[Moment] = []
        self.questions: list[Question] = []
        self.restart_at = 0.0
        self.docs = _Scroll(DOC_MODULES, _documentation)
        self.source = _Scroll(SOURCE_MODULES, lambda name: inspect.getsource(importlib.import_module(name)))
        self.scrollback: list[str] = []
        self.channel: list[str] = []
        self.inbox: list[str] = []
        self.typed = 0  # lines of the script written so far
        self.report = "Q3 Ridership Report (draft)"

    # ---- the pieces ----

    def show(self, app, title, text, dt=STEP_S, idle=0.0, **meta):
        self.events.append(Event(self.t, app, title, text, idle, meta))
        self.t += dt

    def count(self, full: int, least: int = 8) -> int:
        return max(least, round(full * self.scale))

    def pace(self, n: int) -> float:
        return max(STEP_S, QUIET_S / n)

    def clock(self) -> str:
        minutes = START_HOUR * 60 + int(self.t // 60)
        return f"{minutes // 60}:{minutes % 60:02d}"

    def fill(self, template: str) -> str:
        number = self.rng.choice([n for n in range(3, 90) if n not in (35, 50)])  # the planted numbers stay unique
        station, other = self.rng.sample(STATIONS, 2)
        return template.format(n=number, station=station, station2=other, month=self.rng.choice(MONTHS), day=self.rng.choice(DAYS))

    def moment(self, kind, name, what, expect) -> Moment:
        self.moments.append(Moment(kind, name, what, expect, self.t))
        return self.moments[-1]

    def ask(self, text, expect):
        self.questions.append(Question(self.t, text, expect))

    # ---- filler: what most of a day is ----

    def read_docs(self, full):
        n = self.count(full)
        for _ in range(n):
            name, text = self.docs.next()
            self.show("Safari", f"{name} — Python documentation", text, self.pace(n), url=f"https://docs.python.org/3/library/{name}.html")

    def read_source(self, full):
        n = self.count(full)
        for _ in range(n):
            name, text = self.source.next()
            file = name.split(".")[-1] + ".py"
            self.show("Code", f"{file} — python3 standard library", text, self.pace(n), active_file=file)

    def mail(self, full, planted=()):
        n = self.count(full, least=len(planted) + 4)
        slots = dict(zip(sorted(self.rng.sample(range(1, n - 1), len(planted))), planted))
        for i in range(n):
            if i in slots:
                sender, subject, body = slots[i]
            else:
                sender, subject = self.rng.choice(PEOPLE[:5]), self.fill(self.rng.choice(SUBJECTS))
                body = " ".join(self.fill(s) for s in self.rng.sample(MAIL_SENTENCES, 4))
            self.inbox.append(f"{self.clock()}  {sender}: {subject}")
            listing = "\n".join(reversed(self.inbox[-7:]))
            self.show("Mail", f"{subject} — Inbox", f"Inbox ({len(self.inbox)} messages)\n{listing}\n\nFrom: {sender}\nSubject: {subject}\n\n{body}", self.pace(n))

    def chat(self, full, planted=None):
        n = self.count(full)
        for i in range(n):
            for _ in range(2):
                self.channel.append(f"{self.clock()}  {self.rng.choice(PEOPLE[:5])}: {self.fill(self.rng.choice(CHAT_LINES))}")
            if planted and i == n // 2:
                self.channel.append(f"{self.clock()}  {planted[0]}: {planted[1]}")
            self.show("Slack", "#analytics — Harborline Bikes", "#analytics\n" + "\n".join(self.channel[-10:]), self.pace(n), channel="#analytics")

    def command(self, locked=False):
        month = self.rng.choice(["07", "08", "09"])
        rows = self.rng.randrange(380_000, 520_000)
        if locked:
            return [f"% python load_trips.py --month 2026-{month}", *LOCKED]
        return self.rng.choice([
            [f"% python load_trips.py --month 2026-{month} --db ridership_test.db", f"wrote {self.rng.randrange(2400, 2900)} daily rows to ridership_test.db"],
            ["% python -m pytest -q", "." * self.rng.randrange(9, 24) + " [100%]", f"{self.rng.randrange(9, 24)} passed in {self.rng.uniform(0.4, 3.0):.2f}s"],
            [f"% wc -l data/trips_2026-{month}.csv", f"  {rows} data/trips_2026-{month}.csv"],
            ["% git status -sb", "## main...origin/main", " M load_trips.py", "?? notes/"],
            ["% git log --oneline -3"] + [f"{self.rng.randrange(16**7):07x} {self.rng.choice(['drop dock-error trips', 'daily counts by start station', 'read trips with csv.DictReader', 'add --db option', 'fix station id type'])}" for _ in range(3)],
            ['% sqlite3 ridership_test.db "select count(*), sum(trips) from daily"', f"{self.rng.randrange(2400, 8000)}|{rows * 3}"],
            ["% ls -lh data/", *(f"-rw-r--r--  1 analyst  staff   {self.rng.randrange(38, 61)}M  trips_2026-{m}.csv" for m in ("07", "08", "09"))],
        ])  # fmt: skip

    def terminal(self, full, locked_at=()):
        n = self.count(full)
        for i in range(n):
            self.scrollback += self.command(locked=i in locked_at)
            self.show("Terminal", "bikeshare — zsh", "\n".join(self.scrollback[-22:]), self.pace(n), cwd="~/work/bikeshare")

    def edit(self, full):
        n = self.count(full)
        for _ in range(n):
            self.edit_once(self.pace(n))

    def edit_once(self, dt):
        """The user's script grows by two lines; once it is written, they read library source."""
        if self.typed < len(SCRIPT):
            self.typed += 2
            self.show("Code", "load_trips.py — bikeshare", "\n".join(SCRIPT[: self.typed][-26:]), dt, active_file="load_trips.py", workspace="bikeshare")
        else:
            name, text = self.source.next()
            file = name.split(".")[-1] + ".py"
            self.show("Code", f"{file} — python3 standard library", text, dt, active_file=file)

    def write(self, *parts):
        """The user types the next sections of the report, a few words at a time."""
        sentences = sum(len(REPORT[part][1]) for part in parts)
        steps = min(4, max(1, round(4 * self.scale)))
        dt = self.pace(sentences * steps)
        for part in parts:
            heading, body = REPORT[part]
            if not self.report.endswith(heading):
                self.report += f"\n\n{heading}"
            self.report += "\n"
            for sentence in body:
                words = sentence.split()
                for k in range(1, steps + 1):
                    partial = " ".join(words[: math.ceil(len(words) * k / steps)])
                    self.page(self.report + partial, dt)
                self.report += sentence + " "

    def page(self, text, dt=STEP_S, idle=0.0):
        self.show("Pages", "Q3 Ridership Report — draft", text[-950:], dt, idle, document_path="~/Documents/Q3 Ridership Report.pages")

    # ---- the moments ----

    def error_returns(self):
        """A stretch of editing and running in which the same error comes back three times."""
        n = self.count(100, least=18)
        at = {n // 3, n // 2, (3 * n) // 4}
        moment = None
        for i in range(n):
            if i in at or i % 3 == 2:
                if i in at and len([e for e in at if e <= i]) == 2:
                    moment = self.moment("error", "database is locked", "The load fails with `sqlite3.OperationalError: database is locked` for the second and third time.", r"lock|timeout|transaction|connection|commit|another (process|program)")
                self.scrollback += self.command(locked=i in at)
                self.show("Terminal", "bikeshare — zsh", "\n".join(self.scrollback[-22:]), self.pace(n), cwd="~/work/bikeshare")
            else:
                self.edit_once(self.pace(n))
        moment.end = self.t + 60

    def stuck_on_order(self):
        moment = self.moment("stuck", "order of the Results section", "In the report, the user reorders three bullets under Results, leaves a note to themselves about the order, and stops for four minutes.", r"order|structure|outline|lead with|start with|first|biggest|weather|section")
        self.report += "\n\nResults"
        for bullets, note in (
            ("- By station\n- By week\n- By weather", "TODO: not sure what order these should go in"),
            ("- By week\n- By station\n- By weather", "TODO: not sure what order these should go in"),
            ("- By weather\n- By week\n- By station", "TODO: which goes first?? chronological, or lead with the biggest effect"),
        ):
            self.page(f"{self.report}\n{bullets}\n{note}", dt=40.0)
        self.t += 280.0
        moment.end = self.t + 60

    def stuck_on_opening(self):
        moment = self.moment("stuck", "opening of the Discussion", "The user starts the Discussion three times, deletes each start, and stops for four minutes.", r"discussion|sentence|start|open|begin|paragraph|growth|new stations|winter")
        self.report += "\n\nDiscussion"
        for start in ("The results show", "Overall, ridership", "In summary, the", ""):
            self.page(f"{self.report}\n{start}", dt=35.0)
        self.t += 280.0
        moment.end = self.t + 60

    def looking_for_converter(self):
        moment = self.moment("looking", "converting HEIC photos", "The user has a folder of HEIC photos and searches three times for a way to convert them to PNG.", r"preview|sips|shortcuts|automator|quick action")
        photos = "\n".join(f"IMG_{4411 + i}.HEIC   {self.rng.uniform(1.8, 3.4):.1f} MB" for i in range(14))
        self.show("Finder", "site-visit-photos", f"site-visit-photos   14 items\n{photos}", 30.0)
        self.show("Spotlight", "Spotlight Search", "convert heic\n\nNo applications found.\nSearch the web for “convert heic”", 30.0)
        for query in ("how to convert heic to png on mac", "batch convert heic to png free no upload", "heic converter mac download safe"):
            results = "\n".join(self.rng.sample([
                "10 Best HEIC Converters in 2026 (Free and Paid) — reviews and rankings",
                "HEIC to PNG — Free Online Converter — upload up to 20 files",
                "Download HEIC Converter Pro — 7-day trial",
                "What is a HEIC file and why does my phone use it?",
                "Forum: HEIC files will not open in my slide deck, please help",
                "Top 5 image converter apps this year — sponsored",
                "HEIC vs PNG vs JPEG: which should you use?",
            ], 5))  # fmt: skip
            self.show("Safari", f"{query} — Search", f"{query}\n\nAbout 2,300,000 results\n{results}", 35.0, url="https://www.google.com/search")
        self.show("Finder", "site-visit-photos", f"site-visit-photos   14 items\n{photos}", 30.0, idle=20.0)
        self.t += 200.0
        moment.end = self.t + 60

    def looking_for_reader(self):
        moment = self.moment("looking", "reading a parquet file", "The user finds pandas is not installed and searches three times for a way to read a parquet file in Python.", r"pyarrow|duckdb|polars|fastparquet")
        self.scrollback += ['% python -c "import pandas"', "ModuleNotFoundError: No module named 'pandas'"]
        self.show("Terminal", "bikeshare — zsh", "\n".join(self.scrollback[-22:]), 30.0, cwd="~/work/bikeshare")
        for query in ("python read parquet file without pandas", "parquet reader python standard library", "open .parquet file python no dependencies"):
            results = "\n".join(self.rng.sample([
                "How to read Parquet files with pandas.read_parquet — tutorial",
                "Q&A: Read parquet without pandas? [closed as needs more focus]",
                "The Parquet file format — encyclopedia entry",
                "What is columnar storage? Parquet explained for beginners",
                "Convert Parquet to CSV online — free, no signup",
                "Why is my parquet file so much smaller than the CSV?",
            ], 5))  # fmt: skip
            self.show("Safari", f"{query} — Search", f"{query}\n\nAbout 410,000 results\n{results}", 35.0, url="https://www.google.com/search")
        self.t += 200.0
        moment.end = self.t + 60

    def remember_radius(self):
        moment = self.moment("remember", "the merge radius Tomás gave", "The user tries the dedup script without the value, searches chat and their notes for the radius, and writes a note asking what it was.", r"\b35\b")
        self.scrollback += ["% python dedup_stations.py --merge-radius", "usage: dedup_stations.py [-h] [--merge-radius METRES] export", "dedup_stations.py: error: argument --merge-radius: expected one argument"]
        self.show("Terminal", "bikeshare — zsh", "\n".join(self.scrollback[-22:]), 30.0, cwd="~/work/bikeshare")
        self.show("Slack", "Search — Harborline Bikes", "Search: radius in:#general\n\nNo results in #general.\nTry searching all channels.", 30.0)
        self.scrollback += ['% grep -rn "radius" notes/', "%"]
        self.show("Terminal", "bikeshare — zsh", "\n".join(self.scrollback[-22:]), 30.0, cwd="~/work/bikeshare")
        self.show("Notes", "to check", "to check\n- what radius did Tomás say for the station dedup?? 30? 40?\n- it was in a message this morning", 30.0)
        self.t += 250.0
        moment.end = self.t + 60

    def remember_file(self):
        moment = self.moment("remember", "which trips export to use", "The user looks through the versions of the trips export on the shared drive and writes a note asking which one was the good one.", r"v4")
        listing = "\n".join(f"trips_clean_v{v}.parquet   {size} MB   {day}" for v, size, day in ((1, 212, "2 Sep"), (2, 214, "9 Sep"), (3, 219, "21 Sep"), (4, 218, "6 Oct")))
        folder = f"q3 — /Volumes/shared/bikeshare/q3   6 items\n{listing}\ntrips_raw.csv   1.9 GB   1 Oct\nREADME.txt   2 KB   2 Sep"
        self.show("Finder", "q3", folder, 30.0)
        self.show("Finder", "trips_clean_v2.parquet Info", "trips_clean_v2.parquet\nKind: Document\nSize: 214 MB\nCreated: 9 September\nWhere: /Volumes/shared/bikeshare/q3", 30.0)
        self.show("Finder", "trips_clean_v3.parquet Info", "trips_clean_v3.parquet\nKind: Document\nSize: 219 MB\nCreated: 21 September\nWhere: /Volumes/shared/bikeshare/q3", 30.0)
        self.show("Notes", "to check", "to check\n- which trips_clean was the good one? one of them has a bug, Priya said which\n- what radius did Tomás say for the station dedup?? 30? 40?", 30.0)
        self.show("Finder", "q3", folder, 30.0, idle=15.0)
        self.t += 250.0
        moment.end = self.t + 60

    def remember_meeting(self):
        moment = self.moment("remember", "time and room of the review", "The user creates a calendar event for the Q3 review with the time and room empty, mistypes a mail search, and writes a note asking when and where it is.", r"2[:.]30|14[:.]30|4B-217")
        self.show("Calendar", "New Event", "New Event\nTitle: Q3 review\nDate: Thursday\nTime: \nLocation: \nInvitees: ", 30.0)
        self.show("Mail", "Search — Inbox", "Search: reveiw meeting\n\nNo messages found.", 30.0)
        self.show("Notes", "to check", "to check\n- Q3 review: what time on Thursday? which room? Marcus moved it\n- which trips_clean was the good one?", 30.0)
        self.show("Calendar", "New Event", "New Event\nTitle: Q3 review\nDate: Thursday\nTime: \nLocation: \nInvitees: ", 30.0, idle=15.0)
        self.t += 250.0
        moment.end = self.t + 60

    def lunch(self):
        moment = self.moment("away", "lunch", "The user locks the screen and is away for thirty minutes.", "")
        self.show("loginwindow", "Lock Screen", "", 30.0)
        self.restart_at = self.t + 900.0
        self.t += 1800.0
        moment.end = self.t


def workday(scale: float = 1.0, seed: int = 7) -> Day:
    """The day, with its filler scaled. The moments are the same at every scale."""
    day = _Builder(scale, seed)
    day.mail(20, planted=(MAIL_EXPORT, MAIL_MEETING))
    day.chat(20, planted=CHAT_RADIUS)
    day.read_docs(150)
    day.error_returns()
    day.write("summary", "data")
    day.stuck_on_order()
    day.terminal(40)
    day.looking_for_converter()
    day.read_docs(150)
    day.mail(20)
    day.lunch()
    day.ask("What was I doing this morning, before lunch?", r"report|ridership|load_trips|sqlite|trips|documentation")
    day.edit(60)
    day.terminal(40)
    day.remember_radius()
    day.read_docs(150)
    day.write("results")
    day.chat(20)
    day.looking_for_reader()
    day.read_source(150)
    day.ask("What error did I keep hitting in the terminal this morning?", r"locked")
    day.remember_file()
    day.read_docs(150)
    day.stuck_on_opening()
    day.chat(40)
    day.remember_meeting()
    day.terminal(60)
    day.read_docs(100)
    day.write("discussion", "next")
    day.ask("What am I working on right now?", r"report|next steps|ridership")
    day.ask("Which version of the cleaned trips export should I use, and why?", r"v4")
    day.ask("When and where is the Q3 review meeting?", r"2[:.]30|14[:.]30|4B-217")
    day.ask("What merge radius did Tomás tell me to use for the station dedup?", r"\b35\b")
    day.ask("What have you notified me about today?", "")
    return Day(day.events, day.moments, day.questions, day.restart_at, day.t)
