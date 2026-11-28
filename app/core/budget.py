from dataclasses import dataclass

from app.config import settings

_KNOWN_WINDOWS = {
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    "deepseek": 128_000,
    "glm-5": 200_000,
}
_DEFAULT_WINDOW = 32_768


@dataclass(frozen=True)
class ContextBudget:
    window: int
    fixed: int
    sliding: int
    turns: int
    peak: int
    per_turn: int
    limited_by: str
    healthy: bool


def lookup_window(model: str) -> tuple[int, bool]:
    model = model.strip().rsplit("/", 1)[-1].lower()
    for prefix, window in _KNOWN_WINDOWS.items():
        if model.startswith(prefix):
            return window, True
    return _DEFAULT_WINDOW, False


def resolve_window() -> int:
    return settings.model_context_window or lookup_window(settings.chat_model)[0]


def summary_tokens() -> int:
    return settings.summary_inject_segments * settings.summary_tokens_per_segment


def evidence_tokens(top_k: int | None = None) -> int:
    return (settings.retrieval_top_k if top_k is None else top_k) * settings.evidence_tokens_per_chunk


def turn_peak_tokens() -> int:
    return settings.max_user_input_tokens + settings.max_agent_steps * (
        settings.tool_result_max_tokens + settings.agent_step_ai_tokens
    )


def history_per_turn() -> int:
    return settings.max_user_input_tokens + settings.max_output_tokens + (
        settings.max_agent_steps * settings.layer2_tool_keep_tokens
    )


def compute(window: int | None = None) -> ContextBudget:
    window = resolve_window() if window is None else window
    fixed = (settings.system_prompt_tokens + evidence_tokens() + summary_tokens()
             + settings.max_output_tokens + settings.budget_safety_margin)
    peak = turn_peak_tokens()
    per_turn = history_per_turn()
    room = window - fixed - peak
    target = settings.context_budget_turns * per_turn
    return ContextBudget(
        window=window, fixed=fixed, peak=peak, per_turn=per_turn, sliding=max(0, min(target, room)),
        turns=settings.context_budget_turns, limited_by="turns" if target <= room else "window",
        healthy=room >= 0,
    )


def describe(budget: ContextBudget) -> str:
    return (f"window={budget.window} fixed={budget.fixed} peak={budget.peak} sliding={budget.sliding} "
            f"turns={budget.turns} per_turn={budget.per_turn} "
            f"limited_by={budget.limited_by} healthy={budget.healthy}")
