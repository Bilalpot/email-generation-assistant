# Email Generation Assistant — Final Report

**Author:** AI Engineer Candidate
**Stack:** Python + Claude API (`anthropic` SDK), `claude-opus-4-8` and
`claude-haiku-4-5`

---

## 1. The Assistant

The assistant takes three inputs — **Intent**, **Key Facts**, and **Tone** — and
produces a professional email (subject + body). It is a single Messages API call
per email with output constrained to a JSON schema (`reasoning`, `subject`,
`body`).

### 1.1 The Prompt Template (advanced prompting technique)

The production prompt layers **three** advanced techniques in one call. Full
source: [`src/prompts.py`](../src/prompts.py).

**Technique 1 — Role-Playing.** The system prompt casts the model as an *expert
executive communications assistant* with explicit, enumerated standards (include
every fact, never invent details, match tone, stay concise, always greet and
sign off). This reliably lifts register and consistency.

**Technique 2 — Few-Shot Examples.** Two worked `input → output` pairs (a
candidate-interview confirmation and a deadline-extension request) demonstrate
the exact process and output shape, including the reasoning step.

**Technique 3 — Chain-of-Thought.** The model must fill a `reasoning` field
*before* writing — answering: who is the audience, what does the tone sound like,
how will each fact be woven in, and what structure to use. Because reasoning is a
field in the structured output, we get the quality lift of explicit planning
*and* reliable parsing, with the chain-of-thought kept out of the email body.

**Structured output.** `output_config.format` with a JSON schema guarantees a
parseable `{reasoning, subject, body}` object every time.

The exact system prompt (abridged for the role/standards block):

```
You are an expert executive communications assistant. You have spent fifteen
years drafting correspondence for busy professionals...

Your standards, every time:
- Include EVERY key fact provided, woven in naturally rather than listed.
- Never invent details (names, dates, prices, commitments) that were not given.
- Match the requested tone precisely in word choice, warmth, and formality.
- Keep it concise: no filler, no repetition, no corporate cliches.
- Always include an appropriate greeting and sign-off.

[two few-shot examples: reasoning -> subject -> body]

Now write the requested email. Before writing, use the "reasoning" field to
think step by step: (1) audience, (2) tone in practice, (3) how each key fact
is included, (4) structure. Then produce "subject" and "body".
```

A deliberately naive **baseline** prompt (zero-shot, no persona, no examples, no
reasoning step) is also implemented so the *value of the prompting technique
itself* can be measured, not just model vs model.

---

## 2. Evaluation Strategy

### 2.1 Test data

10 unique scenarios, each with an intent, 3–4 key facts, a requested tone, and a
**human reference email** (the ideal output). They span the realistic range of
business email: sales follow-up, RFP, apology + compensation, casual team invite,
urgent outage notice, cold partnership outreach, polite decline, mentor thank-you,
firm overdue-invoice reminder, and a product announcement — covering formal,
casual, empathetic, urgent, and warm tones. Source:
[`data/scenarios.json`](../data/scenarios.json).

### 2.2 The 3 Custom Metrics

All three return **0–100 (higher is better)** so they average into one composite.
Definitions are also emitted to `results/metric_definitions.json` at run time.

#### Custom Metric 1 — Fact Coverage (Fact Recall) · *LLM-as-judge*
- **Focus:** Fact Recall / Specificity.
- **Definition:** Percentage of the user's required key facts the email
  faithfully and accurately includes, minus a penalty for invented facts.
- **Logic:** An LLM judge marks each required fact covered/not (meaning-based,
  not exact string match) and lists any fabricated checkable claims. Base score =
  `100 × covered / total`; each hallucinated claim subtracts 10 points; clamped
  to [0, 100]. Hallucinations are penalised because a fabricated commitment in a
  real email is actively harmful, not merely unhelpful.

#### Custom Metric 2 — Tone Accuracy · *LLM-as-judge*
- **Focus:** Tone Accuracy.
- **Definition:** How closely the email's register, warmth, and formality match
  the explicitly requested tone.
- **Logic:** An LLM judge scores tone alignment against a fixed rubric
  (90–100 spot-on; 70–89 minor drift; 40–69 partially off; 0–39 wrong tone),
  judging tone *only* (not facts or grammar). Score used directly.

#### Custom Metric 3 — Conciseness & Fluency · *Hybrid (Python + LLM-as-judge)*
- **Focus:** Conciseness + Grammar/Fluency.
- **Definition:** Whether the email is tight and well written.
- **Logic:** `final = 0.5 × automated + 0.5 × fluency`, where
  `automated = 0.6 × conciseness + 0.4 × readability`.
  - **Conciseness** (Python): rewards staying within ~10% of the human
    reference's word count; penalises verbosity (−2 pts per 1% over 110% of
    reference) and being far too short.
  - **Readability** (Python): average words-per-sentence, with 12–20 wps ideal;
    choppy or run-on writing loses points.
  - **Fluency** (LLM judge): grammar, natural flow, and professional polish,
    0–100.

This metric deliberately keeps a real *non-LLM* signal (length + readability)
alongside the judge, satisfying the "combination of automated techniques"
requirement across the suite.

**Why a hybrid suite:** Fact Recall and Tone are semantic judgements where an
LLM judge is the right tool; conciseness and readability are mechanical and are
better measured deterministically in Python. One fixed judge model
(`claude-opus-4-8`) scores both approaches under test, keeping the comparison
fair.

### 2.3 Evaluation report output

`src/evaluate.py` runs the 10 scenarios through both approaches and writes:

| File | Contents |
|---|---|
| `results/metric_definitions.json` | Definition + logic for each of the 3 metrics |
| `results/results.csv` | Raw per-scenario, per-approach scores for all 3 metrics + composite |
| `results/results.json` | Full detail: emails, reasoning, per-fact coverage, justifications |
| `results/comparison.md` | Averages, per-metric winner, failure-mode analysis, recommendation |

`results.csv` columns: `scenario_id, intent, tone, approach, fact_coverage,
tone_accuracy, conciseness_fluency, composite`.

---

## 3. Model Comparison and Analysis

**Setup:** the same 10 scenarios and the same 3 custom metrics are run against
two models using the identical advanced prompt — **Model A = Claude Opus 4.8**
vs **Model B = Claude Haiku 4.5**. (The harness can also run advanced-vs-baseline
prompt on one model via `--compare-strategies`.)

Results below are from an actual run (`python src/evaluate.py`); the
authoritative copies live in `results/comparison.md` and `results/results.csv`.

### 3.1 Average scores (10 scenarios)

| Metric | Opus 4.8 (advanced) | Haiku 4.5 (advanced) |
|---|---|---|
| Fact Coverage | 99.0 | **100.0** |
| Tone Accuracy | **93.2** | 91.7 |
| Conciseness & Fluency | **94.5** | 91.3 |
| **Composite** | **95.5** | 94.3 |

### 3.2 Which model performed better?

**Opus 4.8 won on the composite score, 95.5 vs 94.3 — a narrow 1.2-point
margin.** Both models, driven by the advanced prompt, performed strongly across
the board (every composite ≥ 89), which is itself a result: the prompt
engineering lifts even the smaller model to near-parity on most scenarios.

The separation came from **Conciseness & Fluency** (Opus +3.2) and, to a lesser
degree, **Tone Accuracy** (Opus +1.5). Notably, the metrics did *not* split the
way one might assume: **Haiku actually edged Opus on Fact Coverage (100.0 vs
99.0).** Both models were essentially perfect at including the user's facts; the
only point lost in the entire fact dimension was Opus inventing a single detail
(see §3.3). This is a useful, non-obvious finding that the custom metrics
surfaced — raw "which model is smarter" intuition would have predicted the
opposite.

### 3.3 Biggest failure mode of the lower-performing model

The lower-performing model was **Haiku 4.5**, and its weakest metric was
**Conciseness & Fluency** (avg 91.3 vs Opus's 94.5). The starkest single case
was **Scenario 9 (overdue-invoice reminder), where Haiku scored 85.6 vs Opus's
97.0.** Inspecting `results.json` for that scenario, Haiku's email was both
longer-winded and slightly stiffer than the reference — the firm-but-courteous
brief pushed it toward extra hedging and repetition, which the conciseness
heuristic (length vs the human reference) and the fluency judge both docked.
Haiku showed the same pattern more mildly on the thank-you (Scenario 8, 73.1 vs
82.1): warmth came at the cost of length discipline.

This is the model's characteristic failure mode under this prompt: **when a tone
calls for nuance (firmness with courtesy, sincere warmth), Haiku pads — it adds
words and softening clauses rather than landing the point tightly.** It is *not*
a fact-reliability problem; on facts it was flawless.

For completeness, the one place Opus stumbled was the opposite kind of error:
in **Scenario 6 (cold outreach)** it scored 90 on Fact Coverage because it
fabricated a specific claim — "*pairing your reach with our network of
independent shops*" — which the Fact Coverage judge flagged as a hallucinated
commitment (−10). A made-up commitment in a real outreach email is a genuine
business risk, which is exactly why the metric penalises invention, not just
omission.

### 3.4 Production recommendation

**Recommendation: Opus 4.8 for polish-sensitive and high-stakes email; Haiku
4.5 is a strong, cheaper default for routine, fact-driven email.** The
composite gap is only 1.2 points, and the two models differ in *where* they are
weaker, which should drive routing rather than a single blanket choice:

- **Opus 4.8** is the safer pick wherever writing quality carries the message —
  nuanced tones (firm-but-courteous, sincere) and customer- or
  partner-facing copy — because its edge is concentrated in Conciseness &
  Fluency (+3.2) and Tone Accuracy (+1.5). Its one risk to watch is occasional
  invention (Scenario 6), so a fact-check gate is still worthwhile.
- **Haiku 4.5** matched Opus on Fact Coverage (100.0) and stayed ≥ 89 composite
  on every scenario, at roughly **5× lower cost** ($1/$5 vs $5/$25 per 1M
  tokens). For high-volume, fact-driven, neutral-tone email (notifications,
  confirmations, internal updates) it is the better production economics with no
  meaningful accuracy loss.

A sensible production design is **tiered routing**: default to Haiku 4.5, and
escalate to Opus 4.8 for high-stakes intents or nuanced tones — and, regardless
of model, gate any outbound email on a live Fact Coverage check, since the one
real accuracy failure observed (a fabricated commitment) came from the *larger*
model. The custom metrics defined here double as that production guardrail.

---

## Appendix — Reproducing

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
python src/evaluate.py                 # Model A vs Model B
python src/evaluate.py --compare-strategies   # advanced vs baseline prompt
```
