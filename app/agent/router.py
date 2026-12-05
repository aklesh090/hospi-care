"""Turn complexity router selecting LLM_FAST_MODEL vs LLM_MAIN_MODEL (Section 5 & 9)."""

from dataclasses import dataclass
import re

from app.config import Settings, get_settings

_SIMPLE_GREETING_RE = re.compile(
    r"^(hi|hello|hey|namaste|good\s+(morning|afternoon|evening)|thanks|thank\s+you|ok|okay|bye)[\s!.?]*$",
    re.IGNORECASE,
)

_SIMPLE_FAQ_RE = re.compile(
    r"\b(opd\s+timings?|hours|address|location|directions?|parking|insurance|tpa|visiting\s+hours?|lab\s+report|departments?|holidays?)\b",
    re.IGNORECASE,
)

_COMPLEX_ACTION_RE = re.compile(
    r"\b(book|reschedule|cancel|appointment|available|availability|slot|schedule|dob|birth|verify|register|doctor|dr\.?|cardiolog|pediatric|orthoped|gynec|dermatolog|ent|bachche|seene|pain|leave)\b",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    tier: str  # "fast" | "main"
    model: str
    reason: str


def select_model_for_turn(
    user_text: str,
    *,
    has_active_tool_context: bool = False,
    settings: Settings | None = None,
) -> RoutingDecision:
    """Route greetings & simple static KB queries to LLM_FAST_MODEL; complex/mutating turns to LLM_MAIN_MODEL."""
    cfg = settings or get_settings()
    text = (user_text or "").strip()

    if not has_active_tool_context:
        if _SIMPLE_GREETING_RE.match(text):
            return RoutingDecision(tier="fast", model=cfg.llm_fast_model, reason="greeting_or_ack")
        if _SIMPLE_FAQ_RE.search(text) and not _COMPLEX_ACTION_RE.search(text):
            return RoutingDecision(tier="fast", model=cfg.llm_fast_model, reason="simple_kb_faq")

    return RoutingDecision(tier="main", model=cfg.llm_main_model, reason="reasoning_or_workflow")
