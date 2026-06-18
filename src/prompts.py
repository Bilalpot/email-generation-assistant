"""Prompt templates for the Email Generation Assistant.

This module documents and implements the two prompting strategies that the
evaluation harness compares:

  * ``advanced``  - the production strategy. It layers THREE advanced prompt
                    engineering techniques:
                      1. Role-Playing      (persona + standards)
                      2. Few-Shot Examples (two worked input->output pairs)
                      3. Chain-of-Thought  (an explicit planning step that the
                         model fills in *before* writing the email, captured in
                         the ``reasoning`` field of the structured output)
                    Output is constrained with a JSON schema (structured
                    outputs) so the subject and body can be parsed reliably.

  * ``baseline``  - a deliberately naive zero-shot prompt with no persona, no
                    examples, and no reasoning step. It exists so we can also
                    measure the *value of the prompting technique itself*, not
                    just model A vs model B.

The same JSON output schema is used for both strategies so the only thing that
changes between them is the prompt text.
"""

# The JSON schema that constrains the generator's output. The `reasoning` field
# is where the Chain-of-Thought planning lives, so we get the reliability of
# structured output AND the quality lift of explicit reasoning in one call.
EMAIL_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": (
                "Step-by-step plan written BEFORE the email: who the audience "
                "is, how the requested tone should sound, how each key fact "
                "will be woven in naturally, and the intended structure."
            ),
        },
        "subject": {
            "type": "string",
            "description": "A concise, specific subject line.",
        },
        "body": {
            "type": "string",
            "description": (
                "The full email body including greeting and sign-off. Use \\n "
                "for line breaks."
            ),
        },
    },
    "required": ["reasoning", "subject", "body"],
    "additionalProperties": False,
}


# --- ADVANCED STRATEGY -------------------------------------------------------

# Technique 1: Role-Playing. We cast the model as a specialist with explicit
# quality standards, which reliably raises register and consistency.
_ROLE = """You are an expert executive communications assistant. You have spent \
fifteen years drafting correspondence for busy professionals, and you are known \
for emails that are clear, polished, and perfectly matched to the requested tone.

Your standards, every time:
- Include EVERY key fact provided, woven in naturally rather than listed.
- Never invent details (names, dates, prices, commitments) that were not given.
- Match the requested tone precisely in word choice, warmth, and formality.
- Keep it concise: no filler, no repetition, no corporate cliches.
- Always include an appropriate greeting and sign-off."""

# Technique 2: Few-Shot Examples. Two worked examples teach the exact behaviour
# and output shape we want (reasoning -> subject -> body).
_FEWSHOT = """Here are two examples of the quality and process expected.

# EXAMPLE 1
INTENT: Confirm a candidate's interview and share logistics
KEY FACTS:
- Interview is Thursday at 11am
- It will be a 45-minute video call on Zoom
- They will meet two members of the engineering team
TONE: professional and welcoming

OUTPUT:
{
  "reasoning": "Audience is a job candidate who needs reassurance and clear logistics. Professional and welcoming means friendly but not casual. I will confirm the time, state the format and duration, name who they'll meet, and close with an encouraging line. All three facts go in the body cleanly.",
  "subject": "Your interview on Thursday — details inside",
  "body": "Hi Alex,\\n\\nWe're looking forward to speaking with you! This note confirms your interview on Thursday at 11am. It will be a 45-minute video call on Zoom, and you'll be meeting two members of our engineering team.\\n\\nIf any questions come up beforehand, feel free to reach out. See you Thursday!\\n\\nBest,\\nThe Hiring Team"
}

# EXAMPLE 2
INTENT: Ask a colleague for a deadline extension
KEY FACTS:
- The quarterly report is due Friday
- I need until Monday to incorporate the latest sales figures
- I can share a draft of the completed sections now
TONE: polite and professional

OUTPUT:
{
  "reasoning": "Audience is a colleague or manager; I'm making a request so I should be respectful and give a clear reason. Polite and professional. I'll state the ask, justify it briefly with the sales-figures reason, and offer the draft as good faith. All three facts included.",
  "subject": "Quick request: short extension on the quarterly report",
  "body": "Hi Sam,\\n\\nI wanted to check in about the quarterly report due Friday. To make sure the numbers are accurate, I'd like to incorporate the latest sales figures, which means I'd need until Monday to finish.\\n\\nSo you're not left waiting, I'm happy to share a draft of the completed sections now. Please let me know if Monday works for you.\\n\\nThanks for understanding,\\nJamie"
}"""

# Technique 3: Chain-of-Thought. We instruct the model to plan in the
# `reasoning` field first. This forces deliberate fact-coverage and tone
# analysis before a single word of the email is written.
_ADVANCED_INSTRUCTIONS = """Now write the requested email.

Before writing, use the "reasoning" field to think step by step:
  1. Who is the audience and what do they need from this email?
  2. What does the requested tone sound like in practice?
  3. How will each key fact be included naturally?
  4. What is the right structure (greeting, body flow, sign-off)?

Then produce the "subject" and "body". Respond ONLY with the JSON object."""


def build_advanced_system_prompt() -> str:
    """Assemble the full advanced system prompt (role + few-shot + CoT)."""
    return f"{_ROLE}\n\n{_FEWSHOT}\n\n{_ADVANCED_INSTRUCTIONS}"


# --- BASELINE STRATEGY -------------------------------------------------------

def build_baseline_system_prompt() -> str:
    """A naive zero-shot prompt: no persona, no examples, no reasoning step."""
    return (
        "Write a professional email based on the intent, key facts, and tone "
        "the user provides. Respond only with the JSON object containing "
        "'reasoning', 'subject', and 'body' fields."
    )


def build_user_message(intent: str, key_facts: list[str], tone: str) -> str:
    """Format a scenario into the user turn. Identical for both strategies."""
    facts = "\n".join(f"- {fact}" for fact in key_facts)
    return (
        f"INTENT: {intent}\n"
        f"KEY FACTS:\n{facts}\n"
        f"TONE: {tone}"
    )


SYSTEM_PROMPT_BUILDERS = {
    "advanced": build_advanced_system_prompt,
    "baseline": build_baseline_system_prompt,
}
