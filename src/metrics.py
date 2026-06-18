"""Three custom evaluation metrics for the Email Generation Assistant.

Each metric is purpose-built for *this* task (generating a professional email
from an intent, a list of key facts, and a requested tone). All scores are on a
0-100 scale where higher is better, so they can be averaged into one composite.

  Metric 1 - Fact Coverage (Fact Recall)        | LLM-as-judge
  Metric 2 - Tone Accuracy                       | LLM-as-judge
  Metric 3 - Conciseness & Fluency               | Hybrid (Python + LLM-as-judge)

The metric DEFINITIONS and LOGIC are exported via ``METRIC_DEFINITIONS`` so the
evaluation report can document exactly how each score is produced.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import anthropic

# Lazily-created client so this module imports without an API key (lets the
# pure-Python heuristics and METRIC_DEFINITIONS be used/inspected offline).
_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


# A strong, fixed judge model so scoring is consistent across both approaches
# under test. Using one capable judge for everything keeps the comparison fair.
JUDGE_MODEL = "claude-opus-4-8"


# ---------------------------------------------------------------------------
# Metric 1: Fact Coverage (Fact Recall)
# ---------------------------------------------------------------------------
# WHAT IT MEASURES: Did the email faithfully include every key fact the user
#   supplied, without inventing facts that were never given?
# WHY IT MATTERS:   The whole point of the assistant is to weave the user's
#   facts into the email. A beautiful email that drops the price or the meeting
#   time is a failure.
# LOGIC: An LLM judge checks each supplied key fact independently and marks it
#   covered/not covered. The base score is the percentage of facts covered.
#   Hallucinated (invented) facts incur a penalty of 10 points each, because a
#   fabricated commitment in a real email is actively harmful. Score is clamped
#   to [0, 100].

_FACT_RECALL_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "covered": {"type": "boolean"},
                    "justification": {"type": "string"},
                },
                "required": ["fact", "covered", "justification"],
                "additionalProperties": False,
            },
        },
        "hallucinated_facts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific, checkable claims in the email (names, "
            "dates, numbers, commitments) that were NOT in the provided facts.",
        },
    },
    "required": ["facts", "hallucinated_facts"],
    "additionalProperties": False,
}

_HALLUCINATION_PENALTY = 10.0


def fact_coverage(email_body: str, key_facts: list[str]) -> dict:
    facts_block = "\n".join(f"- {f}" for f in key_facts)
    prompt = (
        "You are auditing whether an email included a set of required facts.\n\n"
        f"REQUIRED KEY FACTS:\n{facts_block}\n\n"
        f"EMAIL:\n{email_body}\n\n"
        "For each required fact, decide whether the email conveys it (exact "
        "wording is not required; the meaning must be present and accurate). "
        "Then list any specific, checkable claims the email makes that were NOT "
        "among the required facts (invented names, dates, numbers, prices, or "
        "commitments). Do not flag ordinary greetings, sign-offs, or natural "
        "connective phrasing as hallucinations."
    )
    result = _judge(prompt, _FACT_RECALL_SCHEMA)

    facts = result["facts"]
    total = len(facts) if facts else len(key_facts)
    covered = sum(1 for f in facts if f["covered"])
    coverage_pct = 100.0 * covered / total if total else 0.0

    hallucinations = result.get("hallucinated_facts", [])
    penalty = _HALLUCINATION_PENALTY * len(hallucinations)
    score = max(0.0, min(100.0, coverage_pct - penalty))

    return {
        "score": round(score, 1),
        "facts_total": total,
        "facts_covered": covered,
        "coverage_pct": round(coverage_pct, 1),
        "hallucinations": hallucinations,
        "detail": facts,
    }


# ---------------------------------------------------------------------------
# Metric 2: Tone Accuracy
# ---------------------------------------------------------------------------
# WHAT IT MEASURES: How closely the email's register, warmth, and formality
#   match the tone the user explicitly requested (e.g. "formal", "empathetic",
#   "urgent but reassuring").
# WHY IT MATTERS:   The same facts land very differently depending on tone. A
#   tone mismatch (a breezy apology, a cold thank-you) can damage the
#   relationship the email is meant to serve.
# LOGIC: An LLM judge rates tone alignment 0-100 against a fixed rubric
#   (90-100 nails it; 70-89 close with minor drift; 40-69 partially off; 0-39
#   wrong tone). The numeric score is used directly.

_TONE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "justification": {"type": "string"},
    },
    "required": ["score", "justification"],
    "additionalProperties": False,
}


def tone_accuracy(email_body: str, requested_tone: str) -> dict:
    prompt = (
        "You are judging how well an email matches a REQUESTED tone.\n\n"
        f"REQUESTED TONE: {requested_tone}\n\n"
        f"EMAIL:\n{email_body}\n\n"
        "Rate tone alignment from 0 to 100 using this rubric:\n"
        "  90-100: tone is spot-on in word choice, warmth, and formality.\n"
        "  70-89:  largely correct, with minor drift.\n"
        "  40-69:  partially matches but noticeably off in places.\n"
        "  0-39:   wrong tone for the request.\n"
        "Judge ONLY tone, not factual content or grammar. Give a one-to-two "
        "sentence justification."
    )
    result = _judge(prompt, _TONE_SCHEMA)
    score = max(0.0, min(100.0, float(result["score"])))
    return {"score": round(score, 1), "justification": result["justification"]}


# ---------------------------------------------------------------------------
# Metric 3: Conciseness & Fluency  (HYBRID: Python + LLM)
# ---------------------------------------------------------------------------
# WHAT IT MEASURES: Is the email tight and well-written? Two sub-components:
#   (a) Conciseness  - automated, in Python. Compares the email's length to the
#       human reference and rewards staying close to it. Verbose, padded emails
#       are penalised; so are emails that are far too short to do the job.
#   (b) Readability  - automated, in Python. A custom readability proxy based on
#       average sentence length; professional emails read best at ~12-20 words
#       per sentence.
#   (c) Fluency      - LLM-as-judge. Grammar, natural flow, and professional
#       polish, 0-100.
# WHY IT MATTERS:   Recipients skim. An email can have every fact and the right
#   tone yet still fail if it's bloated, clunky, or grammatically rough.
# LOGIC: final = 0.5 * automated + 0.5 * fluency, where
#        automated = 0.6 * conciseness + 0.4 * readability.
#   The split keeps a real automated (non-LLM) signal in the metric while
#   letting the judge catch quality the heuristics can't see.

_CONCISENESS_WEIGHT = 0.6
_READABILITY_WEIGHT = 0.4
_AUTOMATED_WEIGHT = 0.5
_FLUENCY_WEIGHT = 0.5

_FLUENCY_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "justification": {"type": "string"},
    },
    "required": ["score", "justification"],
    "additionalProperties": False,
}


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _sentence_count(text: str) -> int:
    # Count sentence-ending punctuation; fall back to 1 to avoid div-by-zero.
    sentences = re.split(r"[.!?]+(?:\s|$)", text.strip())
    sentences = [s for s in sentences if s.strip()]
    return max(1, len(sentences))


def _conciseness_subscore(gen_words: int, ref_words: int) -> float:
    """100 when length is within ~10% of the reference; falls off as the email
    grows past it, and also penalises being far too short."""
    if ref_words == 0:
        return 0.0
    ratio = gen_words / ref_words
    if ratio <= 1.1:
        # Reward being at or below reference length, but not absurdly short.
        if ratio >= 0.5:
            return 100.0
        # Too short to plausibly carry the content: scale down toward 0.5 ratio.
        return max(0.0, 100.0 * (ratio / 0.5))
    # Over length: lose 2 points per 1% over 110% of reference.
    over_pct = (ratio - 1.1) * 100.0
    return max(0.0, 100.0 - 2.0 * over_pct)


def _readability_subscore(text: str) -> float:
    """Custom readability proxy: average words per sentence. The 12-20 wpsr band
    scores 100; longer or shorter sentences lose points gradually."""
    awps = _word_count(text) / _sentence_count(text)
    if 12.0 <= awps <= 20.0:
        return 100.0
    if awps < 12.0:
        # Choppy / fragmentary.
        return max(50.0, 100.0 - (12.0 - awps) * 5.0)
    # Run-on sentences.
    return max(30.0, 100.0 - (awps - 20.0) * 4.0)


def conciseness_and_fluency(email_body: str, reference_body: str) -> dict:
    gen_words = _word_count(email_body)
    ref_words = _word_count(reference_body)

    conciseness = _conciseness_subscore(gen_words, ref_words)
    readability = _readability_subscore(email_body)
    automated = (
        _CONCISENESS_WEIGHT * conciseness + _READABILITY_WEIGHT * readability
    )

    prompt = (
        "Rate the writing quality of this email from 0 to 100, judging ONLY "
        "grammar, natural flow, and professional polish (NOT length, tone, or "
        "factual content).\n\n"
        f"EMAIL:\n{email_body}\n\n"
        "90-100: flawless, reads like a skilled professional wrote it. "
        "70-89: solid with small awkward spots. 40-69: noticeable grammar or "
        "phrasing problems. 0-39: hard to read. Give a one-sentence reason."
    )
    fluency_result = _judge(prompt, _FLUENCY_SCHEMA)
    fluency = max(0.0, min(100.0, float(fluency_result["score"])))

    final = _AUTOMATED_WEIGHT * automated + _FLUENCY_WEIGHT * fluency
    return {
        "score": round(final, 1),
        "conciseness_subscore": round(conciseness, 1),
        "readability_subscore": round(readability, 1),
        "fluency_subscore": round(fluency, 1),
        "gen_words": gen_words,
        "ref_words": ref_words,
        "fluency_justification": fluency_result["justification"],
    }


# ---------------------------------------------------------------------------
# Judge helper
# ---------------------------------------------------------------------------
def _judge(prompt: str, schema: dict) -> dict:
    response = _get_client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


# ---------------------------------------------------------------------------
# Public: run all three metrics on one generated email
# ---------------------------------------------------------------------------
@dataclass
class MetricScores:
    fact_coverage: dict
    tone_accuracy: dict
    conciseness_fluency: dict

    @property
    def composite(self) -> float:
        return round(
            (
                self.fact_coverage["score"]
                + self.tone_accuracy["score"]
                + self.conciseness_fluency["score"]
            )
            / 3.0,
            1,
        )


def score_email(
    email_body: str, key_facts: list[str], requested_tone: str, reference_body: str
) -> MetricScores:
    return MetricScores(
        fact_coverage=fact_coverage(email_body, key_facts),
        tone_accuracy=tone_accuracy(email_body, requested_tone),
        conciseness_fluency=conciseness_and_fluency(email_body, reference_body),
    )


# Machine-readable definitions, written into the evaluation report so the logic
# of each metric travels with the results.
METRIC_DEFINITIONS = {
    "fact_coverage": {
        "name": "Fact Coverage (Fact Recall)",
        "focus": "Fact Recall / Specificity",
        "technique": "LLM-as-judge",
        "range": "0-100 (higher is better)",
        "definition": (
            "Percentage of the user's required key facts that the email "
            "faithfully and accurately includes, minus a penalty for invented "
            "facts."
        ),
        "logic": (
            "An LLM judge marks each required fact covered/not covered "
            "(meaning-based, not exact-match). Base score = 100 * covered / "
            "total. Each hallucinated (invented) checkable claim subtracts "
            f"{int(_HALLUCINATION_PENALTY)} points. Clamped to [0, 100]."
        ),
    },
    "tone_accuracy": {
        "name": "Tone Accuracy",
        "focus": "Tone Accuracy",
        "technique": "LLM-as-judge",
        "range": "0-100 (higher is better)",
        "definition": (
            "How closely the email's register, warmth, and formality match the "
            "explicitly requested tone."
        ),
        "logic": (
            "An LLM judge scores tone alignment against a fixed rubric "
            "(90-100 spot-on; 70-89 minor drift; 40-69 partially off; 0-39 "
            "wrong tone), judging tone only. Score used directly."
        ),
    },
    "conciseness_fluency": {
        "name": "Conciseness & Fluency",
        "focus": "Conciseness + Grammar/Fluency",
        "technique": "Hybrid (Python heuristics + LLM-as-judge)",
        "range": "0-100 (higher is better)",
        "definition": (
            "Whether the email is tight and well written: length efficiency vs "
            "the human reference, sentence-level readability, and grammatical "
            "fluency."
        ),
        "logic": (
            "final = 0.5*automated + 0.5*fluency. automated = "
            "0.6*conciseness + 0.4*readability. Conciseness (Python) rewards "
            "staying within ~10% of the reference word count and penalises "
            "verbosity and being far too short. Readability (Python) scores "
            "average words-per-sentence, with 12-20 wps as ideal. Fluency "
            "(LLM judge) rates grammar, flow, and polish 0-100."
        ),
    },
}
