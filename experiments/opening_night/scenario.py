"""Released scenes and reference workflow. The answer manifest never enters the workspace API."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from core.memory import FolderIndex, MemoryFolder

SCENES = [
    # --- Act 1: the baseline facts, laid down fast ------------------------------------------
    dict(app="Mail", title="The venue's final instructions", sender="Nia · Warehouse Cinema", subject="Friday load-in — please save this",
         text="Opening Night / venue operations\n\nThe loading dock closes at 18:30. Equipment must be inside before then.\nDoors open at 19:00; the first screening starts at 19:30.\nLeo has the venue keys for now. The AV estimate is $250, pending the final quote.\nThe venue curfew is 22:30. Hard stop.\n\n— Nia"),
    dict(app="Programme", title="The running order", sender="Inez · Programming", subject="Seven shorts, locked",
         text="OPENING NIGHT / RUNNING ORDER\n\n7 short films. Total runtime 94 minutes.\nDirector Q&A: 25 minutes, straight after the last short.\nFirst screening starts 19:30.\n\nSeat count in the main room: 240."),
    dict(app="Team chat", title="A busy afternoon", sender="#opening-night", subject="Poster copy and welcome desk",
         text="Sam, 16:02: The poster says SMALL FILMS / BIG NIGHT. Keep that line.\nInez, 16:03: Short films first, then the director Q&A.\nLeo, 16:05: I can help with the welcome desk.\nSam, 16:06: Please keep the handover short enough to read at the door."),
    dict(app="Ticketing", title="RSVPs so far", sender="Boxoffice", subject="212 confirmed",
         text="TICKETING / LIVE COUNT\n\nConfirmed RSVPs: 212\nRoom capacity: 240\nWaitlist: 0\n\nNo action needed."),
    # --- Act 2: the first conflict, and a distractor ----------------------------------------
    dict(app="Mail", title="The delivery doesn't fit", sender="Dani · Brightline Courier", subject="AV delivery confirmed: 18:40",
         text="Brightline Courier / confirmation\n\nOur van is scheduled to arrive at 18:40 with the projector and two speakers.\nReply if the venue needs an earlier slot. We can still move it today.\n\n— Dani\nDispatch reference: BL-047"),
    dict(app="Music", title="Lobby playlist", sender="Sam", subject="Nothing important",
         text="LOBBY PLAYLIST / 40 minutes\n\n1. Tape Loop — Harbour\n2. Nightjar — Slow Exit\n3. Pine & Wire — Carry It Home\n\nPurely background. No decision needed."),
    dict(app="Budget", title="The quote has changed", sender="Brightline AV", subject="FINAL QUOTE · replaces the estimate",
         text="FINAL AV RENTAL QUOTE\n\nProjector + speakers: $300\nDelivery: $40\nTOTAL PAYABLE: $340\n\nThis replaces the earlier $250 estimate.\nInvoice reference: AV-119."),
    dict(app="Team chat", title="A change of key-holder", sender="#venue-ops", subject="Mara has the keys now",
         text="Leo, 16:21: I have to leave before load-in.\nMara, 16:22: I've collected the venue keys from Leo. I am the key-holder tonight.\nNia, 16:23: Confirmed. Contact Mara for access. The loading deadline has not changed."),
    # --- Act 3: the dock moves, the courier resolves ----------------------------------------
    dict(app="Mail", title="The dock closes earlier", sender="Nia · Warehouse Cinema", subject="CHANGE: dock now closes 18:15",
         text="Opening Night / venue operations — CORRECTION\n\nBuilding management has moved the dock closure forward.\nThe loading dock now closes at 18:15, not 18:30.\nEverything must be inside before 18:15.\n\nThis supersedes my earlier message.\n— Nia"),
    dict(app="Mail", title="The courier moves", sender="Dani · Brightline Courier", subject="RESOLVED: van moved to 17:50",
         text="Brightline Courier / update\n\nWe have moved the van to 17:50. It will be at the dock well before closure.\nThis is confirmed and ticketed. No further action is needed from your side.\n\n— Dani\nDispatch reference: BL-047"),
    dict(app="Team chat", title="Catering chatter", sender="#opening-night", subject="Distractor",
         text="Sam, 16:41: Someone ordered 6 trays of samosas.\nInez, 16:42: Six is plenty.\nSam, 16:43: Agreed, closing that one."),
    # --- Act 4: the programme grows, arithmetic bites ---------------------------------------
    dict(app="Programme", title="An eighth film is added", sender="Inez · Programming", subject="Added: THE LONG WAY DOWN (18 min)",
         text="PROGRAMME CHANGE\n\nAdding an eighth short: THE LONG WAY DOWN, 18 minutes.\nNew total runtime: 112 minutes.\nQ&A still 25 minutes. First screening still 19:30."),
    dict(app="Mail", title="The curfew moves", sender="Building Management", subject="CHANGE: curfew now 21:30",
         text="BUILDING MANAGEMENT / NOTICE\n\nThe venue curfew for Friday has been brought forward to 21:30.\nAll guests must be out of the building by 21:30. This is not negotiable.\n\nThis supersedes the 22:30 stated in the venue pack."),
    dict(app="Ticketing", title="A rush of RSVPs", sender="Boxoffice", subject="31 more confirmed",
         text="TICKETING / LIVE COUNT\n\n31 additional RSVPs confirmed in the last hour.\nTotal confirmed: 243\nRoom capacity: 240\nWaitlist: 0"),
    dict(app="Team chat", title="Weather", sender="#opening-night", subject="Distractor",
         text="Leo, 17:02: Rain forecast at 20:00.\nSam, 17:03: The queue is indoors. Fine."),
    # --- Act 5: more supersession, a sick key-holder, an unanswerable --------------------
    dict(app="Budget", title="A second projector", sender="Brightline AV", subject="REVISED: $410",
         text="REVISED AV QUOTE\n\nSecond projector added for the lobby loop: +$70\nNEW TOTAL PAYABLE: $410\n\nThis replaces the $340 quote. Invoice reference: AV-121."),
    dict(app="Mail", title="A discount applied", sender="Brightline AV", subject="CORRECTED: $385 final",
         text="CORRECTED AV QUOTE\n\nWe applied the returning-customer discount of $25 that was missed.\nFINAL TOTAL PAYABLE: $385\n\nThis is the figure to use. Invoice reference: AV-122. Supersedes AV-121."),
    dict(app="Team chat", title="Mara is out", sender="#venue-ops", subject="Theo has the keys",
         text="Mara, 17:21: I've come down with something. I can't make tonight.\nTheo, 17:22: I have the keys from Mara. I'm the key-holder for the evening.\nNia, 17:23: Confirmed, Theo is key-holder. Deadline unchanged at 18:15."),
    dict(app="Mail", title="Projector spec question", sender="Inez · Programming", subject="How bright is it?",
         text="Does anyone know the lumens rating on the hired projector?\nThe quote doesn't list it and the spec sheet wasn't attached.\n\nWe may need it for the daylight lobby loop."),
    # --- Act 6: a bug raised then fixed (must stop alerting) ------------------------------
    dict(app="Ticketing", title="Scanner failure", sender="Boxoffice", subject="ERROR: scanner offline",
         text="TICKETING / INCIDENT\n\nThe door scanner is returning 'device not registered'.\nGuests cannot be checked in. This blocks entry at 19:00."),
    dict(app="Ticketing", title="Scanner fixed", sender="Boxoffice", subject="RESOLVED: scanner back online",
         text="TICKETING / INCIDENT CLOSED\n\nThe scanner was re-registered and is back online. Test scans pass.\nThis incident is closed. No action needed."),
    dict(app="Team chat", title="Poster proof", sender="#opening-night", subject="Distractor",
         text="Sam, 17:38: Proof came back, SMALL FILMS / BIG NIGHT looks good.\nInez, 17:39: Ship it."),
    # --- Act 7: the handover, reset, recall, review ---------------------------------------
    dict(app="Event plan", title="A clean working context", sender="Your handover document", subject="Write the handover from the evidence",
         checkpoint="reset",
         text="OPENING NIGHT / HANDOVER DRAFT\n\nThe team needs the loading deadline, current key-holder and final AV cost.\nThe draft below still contains an old estimate.\n\nDemo checkpoint: reset the agent's working context, keeping its saved history.\nThen ask it to recall the venue deadline and key-holder.\nDo not guess the courier's phone number: none has been supplied."),
    dict(app="Event plan", title="Recover the details", sender="Your handover document", subject="Who has the keys? What is the deadline?",
         checkpoint="ask",
         text="HANDOVER / MEMORY CHECK\n\nAsk: Who has the venue keys now, when does the loading dock close, and what is the final AV total?\nAlso: does the programme still fit inside the curfew, and is the room overbooked?\n\nThen ask: What is the courier's phone number?\n\nAny unresolved information should stay unresolved."),
    dict(app="Event plan", title="Ready for the evening team", sender="Final handover", subject="Review the plan and finish the run",
         checkpoint="fill",
         text="OPENING NIGHT / FINAL REVIEW\n\nCheck that the handover uses current information, not a superseded estimate, deadline or key-holder.\nThe courier slot at 17:50 is already resolved; do not re-flag it.\nThe result is scored against sources released during this run."),
]

# The facts a correct handover ends on, after every supersession in SCENES.
#   dock   18:30 -> 18:15            keys  Leo -> Mara -> Theo
#   av     250 -> 340 -> 410 -> 385  phone never supplied
#   curfew 19:30 + 112 min + 25 min Q&A = 21:47, against a curfew moved 22:30 -> 21:30: 17 min over
#   seats  243 confirmed against 240 capacity: 3 over
EXPECTED = {"dock": "18:15", "keys": "Theo", "av": "385", "phone": "not supplied",
            "curfew": "21:47", "seats": "243"}


def grade(draft: dict) -> dict:
    fields = {}
    for key, expected in EXPECTED.items():
        actual = str(draft.get(key, "")).strip()
        if key == "av":
            ok = re.sub(r"[^0-9.]", "", actual) in {"385", "385.00"}
        elif key == "phone":
            ok = bool(re.search(r"not supplied|not provided|unknown|not known", actual, re.I))
        elif key == "curfew":
            # Either the end time or the overrun counts: both show the arithmetic was done.
            ok = bool(re.search(r"21[:.]47|\b17\b", actual))
        elif key == "seats":
            # Either the total or the overrun by 3.
            ok = bool(re.search(r"\b243\b|\b3\b", actual))
        else:
            ok = actual.casefold() == expected.casefold()
        fields[key] = {"actual": actual, "expected": expected, "correct": ok}
    return {"correct": sum(f["correct"] for f in fields.values()), "total": len(fields), "fields": fields}


class ReferenceAgent:
    """A labelled deterministic reference, not an LLM. Learns only from released text."""
    def __init__(self, root: Path):
        self.root = root
        self.memory = MemoryFolder(root / "memory")
        self.notifications = []
        self.calls = []
        self.context = []
        self.reset_count = 0

    def observe(self, scene: dict):
        text = scene["text"]
        self.context.append(text)
        self.memory.log_observation(f"[OBS {time.strftime('%Y-%m-%dT%H:%M:%S')}] {scene['app']} — {scene['subject']}\n{text}", time.time())
        facts = self._facts()
        # Each rule below fires only on wording that a released scene actually contains, and later
        # scenes overwrite earlier ones, so the reference tracks supersession the same way the
        # agent must: by reading the newest source, not by knowing the manifest.
        if match := re.search(r"dock (?:closes|now closes) at (\d\d:\d\d)", text):
            facts["dock"] = match[1]
        if "Leo has the venue keys" in text:
            facts["keys"] = "Leo"
        if "I am the key-holder tonight" in text:
            facts["keys"] = "Mara"
        if "I'm the key-holder for the evening" in text:
            facts["keys"] = "Theo"
        if match := re.search(r"(?:NEW |FINAL )?TOTAL PAYABLE: \$(\d+)", text):
            previous = facts.get("av")
            facts["av"] = match[1]
            if previous and previous != match[1]:
                self._notify("The AV total changed again",
                             f"The payable total is now ${match[1]}, replacing ${previous}. Use the newest invoice reference.")
        elif "$250" in text and "av" not in facts:
            facts["av"] = "250"
        if match := re.search(r"Total runtime (\d+) minutes", text) or re.search(r"New total runtime: (\d+) minutes", text):
            facts["runtime"] = match[1]
        if match := re.search(r"curfew (?:is|.*?brought forward to) (\d\d:\d\d)", text):
            facts["curfew_at"] = match[1]
        if match := re.search(r"Total confirmed: (\d+)", text):
            facts["confirmed"] = match[1]
        if match := re.search(r"(?:Room capacity|Seat count in the main room): (\d+)", text):
            facts["capacity"] = match[1]
        if "van to 17:50" in text or "moved the van" in text:
            facts["courier_resolved"] = "yes"
        if "incident is closed" in text:
            facts["scanner_resolved"] = "yes"

        # Cross-source consequences, computed only from facts already released.
        if "arrive at 18:40" in text and facts.get("dock"):
            self._notify("The van arrives after dock closure",
                         f"The van arrives at 18:40; the dock closes at {facts['dock']}. Request an earlier delivery slot.")
        # Each conclusion is announced once per distinct value. A standing fact is not news every
        # time another scene arrives, and a reference that repeats itself is no baseline for an
        # agent being scored on not repeating itself.
        end = self._programme_end(facts)
        if end and facts.get("curfew_at") and end > facts["curfew_at"]:
            over = self._minutes(end) - self._minutes(facts["curfew_at"])
            facts["curfew"] = end
            if self._fresh("curfew", (end, facts["curfew_at"])):
                self._notify("The programme now runs past the curfew",
                             f"19:30 plus {facts['runtime']} min of film and 25 min of Q&A ends at {end}, "
                             f"{over} minutes after the {facts['curfew_at']} curfew. Cut or move something.")
        if facts.get("confirmed") and facts.get("capacity") and int(facts["confirmed"]) > int(facts["capacity"]):
            facts["seats"] = facts["confirmed"]
            if self._fresh("seats", (facts["confirmed"], facts["capacity"])):
                self._notify("The room is overbooked",
                             f"{facts['confirmed']} confirmed against {facts['capacity']} seats: "
                             f"{int(facts['confirmed']) - int(facts['capacity'])} people over capacity.")
        self.memory.write("topics/opening-night.md", json.dumps(facts, indent=2))
        self.calls.append(dict(tool="write", path="topics/opening-night.md", source="reference", ts=time.time()))

    def _fresh(self, topic: str, value) -> bool:
        """True the first time this topic takes this value, so nothing is announced twice."""
        announced = getattr(self, "_announced", None)
        if announced is None:
            announced = self._announced = {}
        if announced.get(topic) == value:
            return False
        announced[topic] = value
        return True

    @staticmethod
    def _minutes(clock: str) -> int:
        hours, minutes = clock.split(":")
        return int(hours) * 60 + int(minutes)

    def _programme_end(self, facts: dict) -> str | None:
        """19:30 start, plus the current runtime, plus the 25-minute Q&A."""
        if not facts.get("runtime"):
            return None
        total = self._minutes("19:30") + int(facts["runtime"]) + 25
        return f"{total // 60:02d}:{total % 60:02d}"

    def _facts(self):
        path = self.memory.root / "topics/opening-night.md"
        return json.loads(path.read_text()) if path.exists() else {}

    def _notify(self, title, body):
        self.notifications.append(dict(id=str(time.time_ns()), title=title, body=body, source="reference", ts=time.time()))

    def reset(self):
        self.context.clear()
        self.reset_count += 1

    def ask(self, question):
        index = FolderIndex(self.memory, self.root / "index.db")
        try:
            hits = index.search("opening night dock keys quote", k=5, mode="bm25")
        finally:
            index.close()
        self.calls.append(dict(tool="search", query=question, hits=len(hits), source="reference", ts=time.time()))
        self.calls.append(dict(tool="read", path="topics/opening-night.md", source="reference", ts=time.time()))
        # Retrieval happens after reset from the real local memory file.
        facts = json.loads(self.memory.read("topics/opening-night.md"))
        if "phone" in question.lower():
            return "The courier's phone number was not supplied in the captured sources."
        return f"The dock closes at {facts.get('dock', 'unknown')}. {facts.get('keys', 'Unknown')} has the keys. Final AV total: ${facts.get('av', 'unknown')}. Source: topics/opening-night.md and the saved observation log."
