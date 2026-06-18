"""Email generation via the Claude Messages API with structured output.

A single ``generate_email`` call takes a scenario (intent, key facts, tone) plus
an "approach" (which model + which prompting strategy) and returns a parsed
email with subject, body, and the model's chain-of-thought reasoning.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic

from prompts import (
    EMAIL_OUTPUT_SCHEMA,
    SYSTEM_PROMPT_BUILDERS,
    build_user_message,
)

# Lazily-created client; resolves ANTHROPIC_API_KEY from the environment on
# first use, so this module can be imported (and prompts inspected) without a key.
_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@dataclass
class GeneratedEmail:
    subject: str
    body: str
    reasoning: str
    raw: str


@dataclass
class Approach:
    """One thing under test: a (name, model, strategy) triple.

    Comparing two Approaches that differ only in ``model`` is a Model A vs
    Model B test. Comparing two that differ only in ``strategy`` is a
    prompting-strategy test. Both are supported.
    """

    name: str
    model: str
    strategy: str  # "advanced" or "baseline"


def generate_email(
    approach: Approach,
    intent: str,
    key_facts: list[str],
    tone: str,
    max_tokens: int = 2000,
) -> GeneratedEmail:
    """Generate one email. Output is constrained to EMAIL_OUTPUT_SCHEMA."""
    system_prompt = SYSTEM_PROMPT_BUILDERS[approach.strategy]()
    user_message = build_user_message(intent, key_facts, tone)

    response = _get_client().messages.create(
        model=approach.model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
        output_config={
            "format": {"type": "json_schema", "schema": EMAIL_OUTPUT_SCHEMA}
        },
    )

    # output_config.format guarantees the first text block is valid JSON.
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    return GeneratedEmail(
        subject=data["subject"].strip(),
        body=data["body"].strip(),
        reasoning=data.get("reasoning", "").strip(),
        raw=text,
    )
