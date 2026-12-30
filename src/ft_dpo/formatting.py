"""Strict chat prompt formatting and standardized refusal phrasing."""

from __future__ import annotations

from typing import Any

REFUSAL_TEXT = (
    "The provided 10-K excerpt does not contain sufficient information to answer this question."
)

SYSTEM_PROMPT = (
    "You are a concise, precise financial analyst. Answer the question using ONLY the provided "
    "SEC 10-K excerpt. Quote exact figures, units, and fiscal years when present. "
    f'If the excerpt does not contain enough information to answer the question, respond exactly with: "{REFUSAL_TEXT}"'
)


def build_user_prompt(context: str, question: str) -> str:
    """Format a 10-K excerpt and question into the user message body."""
    return (
        f"### 10-K Excerpt\n{context.strip()}\n\n"
        f"### Question\n{question.strip()}\n\n"
        "### Answer"
    )


def build_messages(
    context: str,
    question: str,
    answer: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages compatible with tokenizer.apply_chat_template."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(context, question)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def render_chat_prompt(
    context: str,
    question: str,
    tokenizer: Any | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a prompt string using the tokenizer chat template when provided."""
    messages = build_messages(context, question)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )
    parts = [f"<|{m['role']}|>\n{m['content']}" for m in messages]
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "\n\n".join(parts)
