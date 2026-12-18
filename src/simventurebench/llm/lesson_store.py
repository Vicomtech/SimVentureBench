"""Phase 6: markdown-backed lesson store (the learning "spine").

Lessons are persisted as a human-readable, diff-able markdown file — one bullet
per lesson, with a trailing HTML comment carrying the structured fields so the
file round-trips cleanly:

    - **lunch_peak overshoot**: ramp ~10 min before noon <!-- {"support": 3, "kpi_delta": 150.0} -->

The visible text feeds the controller's system prompt; the JSON comment is
parsed back on load. This deliberately replaces Phase 4's SQLite DailyAdvice
layer with something simpler and inspectable.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from simventurebench.llm.prompts import (
    METHOD_LOOP_FIXES,
    PHASE6_LESSON_HEADER,
    PHASE6_LESSON_TEMPLATE,
    PHASE6_NO_LESSONS,
)
from simventurebench.llm.schemas import Lesson
from simventurebench.protocol.config import TIMESTEP
from simventurebench.protocol.ventilation import CO2_OUTDOOR_PPM, VENT_MAX, VENT_MIN, VENT_STEP

# Matches a single lesson bullet with its trailing JSON metadata comment.
_LINE_RE = re.compile(
    r"^- \*\*(?P<pattern>.+?)\*\*: (?P<guidance>.*?) <!-- (?P<meta>\{.*\}) -->\s*$"
)


#: Retained candidates per rendered lesson. The store keeps a pool larger than what
#: it shows the controller, so a new pattern survives as a candidate, gains support
#: if it recurs, and can overtake -- instead of being cut the night it appears.
POOL_FACTOR = 3

#: An ACH value a lesson advises: "ACH to 5.00", "ACH ≥3.50", "+12.00 ACH". Not a CO2
#: figure ("threshold to >980 ppm"), a time ("ACH at 10:30"), a duration ("≤30 sec"),
#: a step without the unit ("+0.50 baseline ACH") or a dose ("4.083 ACH·h"). Built
#: against the 1,371 guidance texts on disk, 2026-09-25.
_ADVISED_ACH = re.compile(
    r"ACH(?!\s*·\s*h)[^\d\n]{0,12}?(\d+(?:\.\d+)?)(?![\d.:])(?!\s*(?:ppm|%|min|sec|s\b|h\b))"
    r"|(\d+(?:\.\d+)?)(?![\d.:])\**\s*ACH(?!\s*·\s*h)"
)
#: A guidance's history tail ("— today's breach (+1479) persists despite +8.50 avg
#: ACH"). The controller's prompt carries rules only: history there cost it air even
#: when true (measured on a development run of LLM-Lessons).
_HISTORY_TAIL = re.compile(r"\s*—.*$", re.S)
#: History in parentheses -- "(previously 2.5; peak CO2 798 ppm yesterday)", "(reconfirm;
#: yesterday max CO2=935 ppm)" -- which the v5 reflector still wrote now and then.
#: Time windows such as "(09:30–11:10)" carry none of these words and are kept.
_HISTORY_PARENS = re.compile(
    r"\s*\([^()]*\b(?:previously|prior|yesterday|today|reconfirm\w*|despite|was|were)\b[^()]*\)", re.I)

#: A rule as the v5+ reflector writes it: "If CO2 > **900 ppm** between **13:40–13:50**, set
#: ACH to **2.25**." The window is optional (room 9 writes none). Parses all 2,686 rules
#: the v6 run stored, 2026-09-25.
_RULE = re.compile(
    r"CO[2₂]\s*(?P<op>[<>≥≤])=?\s*\**(?P<trigger>\d+)\s*ppm(?P<middle>.*?)"
    r"ACH\s*(?:to|=)?\s*\**(?P<ach>\d+(?:\.\d+)?)", re.S)
_WINDOW = re.compile(r"(?P<start>\d{1,2}:\d{2})\s*[–-]\s*(?P<end>\d{1,2}:\d{2})")

#: The most one night's rewrite may move an existing rule: one actuator step, one control
#: step per window edge, and a trigger change the size of v6's room-9 drift that worked
#: (820 -> 560 ppm over 21 nights). v6 rewrote room 6's consolidated rules by +/-0.70 ACH
#: and shifted their windows ~65 min a night, so one night's opinion replaced a rule
#: backed by 60-90 nights.
MAX_ACH_STEP = VENT_STEP
MAX_TRIGGER_STEP_PPM = 50
MAX_WINDOW_STEP_MIN = TIMESTEP


def _minutes(clock: str) -> int:
    hours, minutes = clock.split(":")
    return int(hours) * 60 + int(minutes)


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _toward(old: float, new: float, step: float) -> float:
    """``new``, but no further than ``step`` from ``old``."""
    return min(max(new, old - step), old + step)


def limit_rewrite(old: str, new: str) -> str | None:
    """The proposed rule moved at most one step from the stored one, in the proposal's words.

    Returns the proposal unchanged when the stored rule is not a parseable rule (nothing to
    limit against), and None -- keep the stored rule -- when the proposal is not a parseable
    rule or flips its comparison: that is a different rule, not a revision of this one.

    A stored trigger at or below outdoor CO2 is always (or never) met, so it holds no learned
    threshold and the proposal's trigger passes unlimited. Room 9's v6 store held "CO2 >
    300 ppm" rules; limited, the reflector's repairs (to 850 ppm) moved them 50 ppm a night
    and the room lost 1.9 pts.
    """
    before, after = _RULE.search(old), _RULE.search(new)
    if before is None:
        return new
    if after is None or after["op"] != before["op"]:
        return None
    trigger_step = MAX_TRIGGER_STEP_PPM if int(before["trigger"]) > CO2_OUTDOOR_PPM else float("inf")
    edits = [(after.span("trigger"), str(round(_toward(
                 int(before["trigger"]), int(after["trigger"]), trigger_step)))),
             (after.span("ach"), f"{_toward(float(before['ach']), float(after['ach']), MAX_ACH_STEP):.2f}")]
    window_before, window_after = _WINDOW.search(before["middle"]), _WINDOW.search(after["middle"])
    if window_before and window_after:
        offset = after.start("middle")
        start = _toward(_minutes(window_before["start"]), _minutes(window_after["start"]), MAX_WINDOW_STEP_MIN)
        end = _toward(_minutes(window_before["end"]), _minutes(window_after["end"]), MAX_WINDOW_STEP_MIN)
        end = max(end, start + MAX_WINDOW_STEP_MIN)
        edits += [((offset + window_after.start("start"), offset + window_after.end("start")), _clock(int(start))),
                  ((offset + window_after.start("end"), offset + window_after.end("end")), _clock(int(end)))]
    for (begin, finish), text in sorted(edits, reverse=True):
        new = new[:begin] + text + new[finish:]
    return new


def _score(lesson: Lesson) -> tuple[int, float]:
    """Ranking key: corroboration first, effect size only to break ties.

    Was ``support × |kpi_delta|``, which is zero whenever the reflector reports no
    effect -- 58 % of one development run's lessons -- and a store full of zero scores kept its
    oldest entries forever and dropped every new one.
    """
    return lesson.support, abs(lesson.kpi_delta)


def _legacy_score(lesson: Lesson) -> float:
    """v4's ranking key, kept for the leave-one-out run without the ranking fix."""
    return lesson.support * abs(lesson.kpi_delta)


def advises_out_of_range(guidance: str) -> bool:
    """True if the guidance advises a ventilation rate the actuator cannot deliver."""
    values = [float(a or b) for a, b in _ADVISED_ACH.findall(guidance)]
    return any(not VENT_MIN <= v <= VENT_MAX for v in values)


def rule_only(guidance: str) -> str:
    """The guidance without its history tail -- what the controller should see."""
    return _HISTORY_PARENS.sub("", _HISTORY_TAIL.sub("", guidance)).strip()


class LessonStore:
    """Continuous, markdown-backed store of operating lessons for one room.

    Args:
        path:        Path to the lessons markdown file.
        room_id:     Room these lessons belong to (set on merged lessons).
        max_lessons: Lessons rendered into the controller prompt (top by support,
                     then |kpi_delta|). ``POOL_FACTOR`` times as many are retained
                     as candidates.
        min_support: Minimum corroboration before a lesson is rendered into the
                     controller prompt (lessons below this are provisional).
        start_fresh: Archive any pre-existing lessons file to ``.prev`` so the
                     run starts from an empty store. 🔴 DEFAULT TRUE, because
                     the alternative silently corrupts comparisons: a store
                     reads whatever file is already on disk, several
                     ``lessons*.md`` from earlier runs are git-tracked (so
                     ``git status`` stays clean and they are easy to miss), and
                     one carried ``support`` counts up to 78. In the
                     ablation of the nightly reflection that hits
                     asymmetrically -- three of five ablation cells have a file
                     on disk and two do not -- which is a confound inside the
                     paper's centrepiece. Pass False only to deliberately
                     continue a previous run's learning.
    """

    def __init__(
        self,
        path: str | Path,
        room_id: int,
        max_lessons: int = 5,
        min_support: int = 1,
        start_fresh: bool = True,
        fixes: frozenset[str] = METHOD_LOOP_FIXES,
    ) -> None:
        self._path = Path(path)
        self._room_id = room_id
        self._max_lessons = max_lessons
        # Each v5 fix can be switched off for the leave-one-out tests; off means v4's behaviour.
        self._fixes = fixes
        self._key = _score if "ranking" in fixes else _legacy_score
        self._pool_size = POOL_FACTOR * max_lessons if "ranking" in fixes else max_lessons
        self._min_support = min_support
        self._frozen = False
        #: Proposals the last update refused because they advise ACH outside the
        #: actuator's range -- recorded, not silently dropped.
        self.last_rejected: list[Lesson] = []
        #: Rewrites the step limit refused outright (unparseable, or a flipped comparison).
        self.last_held: list[Lesson] = []
        if start_fresh:
            self._archive_existing()

    # ── Setup ────────────────────────────────────────────────────────────────

    def _archive_existing(self) -> None:
        """Move any pre-existing lessons file aside to ``<name>.prev``.

        Renamed rather than deleted: an accumulated lesson file is research data
        and one of the few artifacts showing what the loop actually learned. Any
        older ``.prev`` is replaced, so only the immediately-preceding run is
        kept.

        Raises:
            AssertionError: If the store is somehow non-empty afterwards.
        """
        if self._path.exists():
            previous = self._path.with_suffix(self._path.suffix + ".prev")
            self._path.replace(previous)
            print(f"  archived prior lessons → {previous}")
        assert not self._load(), f"lesson store not empty at day 0: {self._path}"

    # ── Public interface ────────────────────────────────────────────────────

    def current(self) -> list[Lesson]:
        """Return the lessons shown to the controller: the top of the pool."""
        return self.pool()[: self._max_lessons]

    def pool(self) -> list[Lesson]:
        """Return every retained lesson, rendered ones first."""
        lessons = self._load()
        lessons.sort(key=self._key, reverse=True)
        return lessons

    def update(self, new: list[Lesson]) -> None:
        """Merge new lessons by pattern, cap to the pool size, and persist.

        Matching patterns (case-insensitive) increment ``support`` and refresh
        guidance/kpi_delta -- with ``step_limit``, the guidance moves at most one step
        (``limit_rewrite``) and a rewrite it cannot read as the same rule is held in
        ``last_held`` without corroborating; unseen patterns are appended. A proposal advising ACH
        outside [VENT_MIN, VENT_MAX] is refused whole -- it neither enters nor
        overwrites or corroborates the lesson it matches -- and kept in
        ``last_rejected``.

        Raises:
            RuntimeError: if the store has been frozen.
        """
        if self._frozen:
            raise RuntimeError("LessonStore is frozen; no further updates allowed.")

        merged = self._load()
        index = {lesson.pattern.strip().lower(): lesson for lesson in merged}
        self.last_rejected = ([entry for entry in new if advises_out_of_range(entry.guidance)]
                              if "range_guard" in self._fixes else [])
        self.last_held = []

        for entry in new:
            if entry in self.last_rejected:
                continue
            key = entry.pattern.strip().lower()
            existing = index.get(key)
            if existing is not None:
                guidance = (limit_rewrite(existing.guidance, entry.guidance)
                            if "step_limit" in self._fixes else entry.guidance)
                if guidance is None:
                    self.last_held.append(entry)
                    continue
                existing.support += 1
                existing.guidance = guidance
                existing.kpi_delta = entry.kpi_delta
            else:
                entry.room_id = self._room_id
                merged.append(entry)
                index[key] = entry

        merged.sort(key=self._key, reverse=True)
        self._write(merged[: self._pool_size])

    def render_block(self) -> str:
        """Render the prompt-ready LESSONS block (corroborated lessons only)."""
        lessons = [l for l in self.current() if l.support >= self._min_support]
        if not lessons:
            return PHASE6_NO_LESSONS
        lines = [PHASE6_LESSON_HEADER]
        for lesson in lessons:
            lines.append(
                PHASE6_LESSON_TEMPLATE.format(
                    pattern=lesson.pattern,
                    guidance=rule_only(lesson.guidance) if "rules_only" in self._fixes else lesson.guidance,
                )
            )
        return "\n".join(lines) + "\n"

    def freeze(self) -> list[Lesson]:
        """Snapshot current lessons to a frozen file and lock further writes.

        Returns:
            The frozen list of lessons.
        """
        lessons = self.current()
        frozen_path = self._path.with_name(f"lessons_frozen_room{self._room_id}.md")
        self._write(lessons, path=frozen_path)
        self._frozen = True
        return lessons

    # ── Private helpers ──────────────────────────────────────────────────────

    def _load(self) -> list[Lesson]:
        """Parse all lessons from the markdown file (empty list if absent)."""
        if not self._path.exists():
            return []
        lessons: list[Lesson] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            match = _LINE_RE.match(line)
            if match is None:
                continue
            meta = json.loads(match.group("meta"))
            lessons.append(
                Lesson(
                    room_id=self._room_id,
                    pattern=match.group("pattern"),
                    guidance=match.group("guidance"),
                    support=int(meta.get("support", 1)),
                    kpi_delta=float(meta.get("kpi_delta", 0.0)),
                )
            )
        return lessons

    def _write(self, lessons: list[Lesson], path: Path | None = None) -> None:
        """Serialise lessons to markdown (creating parent dirs as needed)."""
        target = path or self._path
        target.parent.mkdir(parents=True, exist_ok=True)
        header = f"# Lessons — room {self._room_id}\n\n"
        body_lines = []
        for lesson in lessons:
            meta = json.dumps({"support": lesson.support, "kpi_delta": lesson.kpi_delta})
            body_lines.append(
                f"- **{lesson.pattern}**: {lesson.guidance} <!-- {meta} -->"
            )
        body = "\n".join(body_lines) + ("\n" if body_lines else "")
        target.write_text(header + body, encoding="utf-8")
