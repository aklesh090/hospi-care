"""Backend-enforced safety guards: S1 (No false confirmations) & S6 (Emergency detection)."""

from dataclasses import dataclass
import re
from typing import Any

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

EMERGENCY_RESPONSE = (
    "This may be an emergency. Please come to our Emergency department right away or call 108. "
    "Would you like me to connect you to our front desk staff immediately?"
)

SAFE_UNCONFIRMED_FALLBACK = (
    "I could not complete or confirm that appointment action in our system yet. "
    "Would you like me to try again or connect you to our front desk?"
)

# English + Hindi/Hinglish emergency symptom triggers (Rule S6)
_EMERGENCY_PATTERNS = [
    r"\bchest\s+pain\b",
    r"\bchest\s+tightness\b",
    r"\bheart\s+attack\b",
    r"\bbreathing\s+difficulty\b",
    r"\bdifficulty\s+breathing\b",
    r"\bshortness\s+of\s+breath\b",
    r"\bcan'?t\s+breathe\b",
    r"\bunconscious\b",
    r"\bfainted\b",
    r"\bheavy\s+bleeding\b",
    r"\bsevere\s+bleeding\b",
    r"\bstroke\b",
    r"\bseizure\b",
    r"\bpoisoning\b",
    r"\bseene\s+mein\s+dard\b",
    r"\bchhati\s+mein\s+dard\b",
    r"\bsaans\s+(lene\s+mein|nahi|phool)\b",
    r"\bbehosh\b",
    r"\bzyada\s+khoon\b",
    r"\bdil\s+ka\s+daura\b",
]
_EMERGENCY_RE = re.compile("|".join(_EMERGENCY_PATTERNS), re.IGNORECASE)

# Confirmation assertions blocked unless mutating appointment tool succeeded (Rule S1).
# Questions asking the user for permission ("Would you like me to book...?", "Are you sure you want to cancel...?")
# are intentionally NOT matched here.
_CONFIRMATION_CLAIM_PATTERNS = [
    r"\b(is|has\s+been|have|was)\s+(now\s+)?(booked|confirmed|rescheduled|cancelled|canceled)\b",
    r"\b(i'?ve|i\s+have)\s+(booked|confirmed|rescheduled|cancelled|canceled)\b",
    r"\b(your\s+)?(booking|appointment|reschedule|cancellation)\s+(is|has\s+been)\s+(confirmed|completed|done|booked|cancelled|canceled)\b",
    r"\bappointment\s+(id|number)\s*(is|:)?\s*#?\d+\b",
    r"\bbooking\s+(id|number)\s*(is|:)?\s*#?\d+\b",
    r"\b(book|confirm|reschedule|cancel)\s+ho\s+(gaya|gayi|chuka|chuki)\b",
    r"\bconfirm\s+kar\s+diya\b",
    r"\bbook\s+kar\s+diya\b",
    r"\bcancel\s+kar\s+diya\b",
]
_CONFIRMATION_CLAIM_RE = re.compile("|".join(_CONFIRMATION_CLAIM_PATTERNS), re.IGNORECASE)

MUTATING_APPT_TOOLS = {
    "book_appointment",
    "reschedule_appointment",
    "cancel_appointment",
}

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]+")
_WHITESPACE_RE = re.compile(r"\s+")
_MISSING_SPACE_Q_RE = re.compile(r"([?!])([A-Za-z])")
_MISSING_SPACE_PERIOD_RE = re.compile(r"([a-z0-9])\.([A-Z][a-z])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!Dr)(?<!Mr)(?<!Ms)(?<!Mrs)(?<=[.?!])\s+")


def clean_agent_response(agent_text: str) -> str:
    """Normalize invisible chars/spacing, deduplicate sentences, and keep at most one question per turn."""
    text = _INVISIBLE_CHARS_RE.sub("", agent_text or "")
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""
    text = _MISSING_SPACE_Q_RE.sub(r"\1 \2", text)
    text = _MISSING_SPACE_PERIOD_RE.sub(r"\1. \2", text)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    kept: list[str] = []
    seen_norm: set[str] = set()
    for sentence in sentences:
        norm = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        kept.append(sentence)
        if sentence.endswith("?"):
            break
    return " ".join(kept).strip()


def is_emergency_text(text: str) -> bool:
    """Return True if caller utterance contains emergency symptom keywords (S6)."""
    if not text:
        return False
    return bool(_EMERGENCY_RE.search(text))


def _has_valid_mutation_confirmation(
    tool_results_this_turn: list[tuple[str, dict[str, Any]]],
) -> bool:
    """Return True only if a mutating appointment tool returned status=='ok' with appointment_id in this turn."""
    for tool_name, res in tool_results_this_turn:
        if tool_name in MUTATING_APPT_TOOLS and isinstance(res, dict):
            if res.get("status") == "ok" and res.get("data", {}).get("appointment_id"):
                return True
    return False


@dataclass
class GuardResult:
    text: str
    blocked: bool
    reason: str | None = None


def check_response_guard(
    agent_text: str,
    tool_results_this_turn: list[tuple[str, dict[str, Any]]] | None = None,
) -> GuardResult:
    """Enforce S1: block confirmation language if no backend appointment tool succeeded this turn."""
    text = (agent_text or "").strip()
    if not text:
        return GuardResult(text=text, blocked=False)

    if _CONFIRMATION_CLAIM_RE.search(text):
        if not _has_valid_mutation_confirmation(tool_results_this_turn or []):
            return GuardResult(
                text=SAFE_UNCONFIRMED_FALLBACK,
                blocked=True,
                reason="S1_UNCONFIRMED_MUTATION",
            )
    return GuardResult(text=text, blocked=False)


class ResponseGuardProcessor(FrameProcessor):
    """Pipecat pipeline processor buffering each short LLM response to enforce Rule S1 before TTS."""

    def __init__(self, turn_tool_results_getter, **kwargs):
        super().__init__(**kwargs)
        self._get_turn_tool_results = turn_tool_results_getter
        self._in_response = False
        self._buffer: list[str] = []
        self.blocked_count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._in_response = True
            self._buffer.clear()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TextFrame) and self._in_response:
            self._buffer.append(frame.text)
            return

        if isinstance(frame, LLMFullResponseEndFrame) and self._in_response:
            self._in_response = False
            full_text = "".join(self._buffer).strip()
            self._buffer.clear()
            if full_text:
                checked = check_response_guard(full_text, self._get_turn_tool_results())
                if checked.blocked:
                    self.blocked_count += 1
                cleaned_text = clean_agent_response(checked.text)
                if cleaned_text:
                    await self.push_frame(TextFrame(text=cleaned_text), direction)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)
