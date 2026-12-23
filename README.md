# InternShield

**Live internship discovery with explainable scam screening.**

InternShield pulls currently published internships from employer job boards, runs every
description through a trained ML detector, and shows the exact evidence behind each risk
score. It refreshes on a schedule, can be refreshed by hand, and never shows a sample
listing as if it were live. On top of the detector sits a **Safety Copilot**: a tool-using
agent that combines the detector with hybrid BM25 + embedding retrieval over a curated
safety handbook, optional local Qwen2.5-1.5B-Instruct synthesis (PyTorch + Hugging Face
Transformers), and deterministic output guardrails.

![Dashboard](docs/dashboard.png)

**Live sources:** Greenhouse and Ashby (public, keyless). Lever and Adzuna adapters are
implemented but report **not configured** unless you supply sites/keys. There is no mock
mode and no seeded data.

![Safety Copilot answering a fee scam with cited handbook sources](docs/copilot.png)

---

## What it actually does

- **Discovery.** Fetches every internship on the configured company boards, keeps the
  source, original URL, board, first-seen and last-seen timestamps.
- **Automatic scoring.** New or edited descriptions are analysed automatically: a
  TF-IDF logistic-regression model trained on EMSCAD, plus 14 explicit red-flag rules.
- **Explainability.** Each card can open to the matched phrases (with the quoted snippet),
  the policy reason, and the model score. The score is a screening signal, not a verdict.
- **Expiry.** When a source returns a complete board, listings that disappeared are marked
  `removed` and drop out of the active list. Sources that return a search slice (Adzuna)
  never expire listings, because absence from a search page is not evidence of removal.
- **Continuous updates.** A background job re-syncs every 15 minutes (configurable).
  The dashboard polls and updates without a restart.
- **Manual investigation.** Paste a recruiter message or an original posting URL and get
  the same assessment, with SSRF-protected fetching.
- **Safety Copilot.** Ask a question about a pasted message or a live listing. The agent
  plans tool calls, runs the detector, retrieves cited guidance from the safety handbook,
  reflects on missing evidence, and synthesises an answer that deterministic guardrails
  verify before it is shown.

## Live sources, honestly

| Source | Auth | Removal detection | Default state |
|---|---|---|---|
| Greenhouse | none (public board API) | yes — full board per company | **live** |
| Ashby | none (public posting API) | yes — full board per org | **live** |
| Lever | none, but many public sites retired | yes — full board per site | not configured (`LEVER_SITES` empty) |
| Adzuna | free app id + key | no — search results are a slice | not configured (`ADZUNA_*` empty) |

Source status is stored and displayed with the error message, last attempt and last
success. A failing source does not wipe its listings; cards show *not seen recently*
instead of pretending they are fresh.

## Architecture

```
Greenhouse ─┐
Ashby ──────┼─► ingest (async, 16 conns) ─► normalise ─► dedupe by (source, id)
Lever ──────┤                                      │
Adzuna ─────┘                                      ▼
                                        detector: TF-IDF + red-flag rules
                                                   │  score + evidence
                                                   ▼
                                     SQLite (listings, predictions, sources)
                                                   │
                          FastAPI ─────────────────┼──► live dashboard (poll)
                             │                     │
                             ├── /api/analyze ──► URL fetch (SSRF guard) or pasted text
                             │
                             └── /api/copilot ──► Safety Copilot agent
                                                    plan → tools → reflect → synthesise → verify
                                                      │        │         │            │
                                                 detector  handbook  BM25 +    guardrails
                                                  tool     search   MiniLM     (citations, PII,
                                                             (63 chunks) dense    numbers, actions)
                                                                 │
                                                          optional local HF LLM
                                                          (Qwen2.5-1.5B-Instruct)
```

- `app/providers/` — one adapter per API, same normalised `Job` shape.
- `app/ml/` — features, risk policy, training, inference.
- `app/copilot/` — Safety Copilot: corpus, hybrid retrieval, local LLM wrapper, agent loop,
  guardrails, tools, index builder, evaluation harness.
- `app/ingest.py` — fetch → analyse → upsert → expire, with per-source status.
- `app/db.py` — SQLite schema and queries; prediction history is append-only.
- `app/security.py` — http/https only, ports 80/443, private IPs blocked, 2 MB cap.

## Detection model

**Training data:** EMSCAD (Employment Scam Aegean Dataset) — 17,880 real job postings,
866 manually labelled fraudulent, published 2012–2014. The model is a **screening aid**;
EMSCAD's base rate (4.8%) is deliberately enriched and is not the live feed's base rate.

Downloaded by `python -m app.ml.download_data`, with SHA-256 verification. The CSV is
git-ignored.

**Features:** word 1–2 grams + character 3–5 grams (60k each), the 14 red-flag indicators,
and text-format/contact signals. Only fields that exist on a live posting are used — no
EMSCAD-only columns such as `has_company_logo`.

**Split:** 70% train / 10% validation / 20% holdout. The decision threshold is chosen on
validation only; the holdout is touched once.

| Holdout metric | Value |
|---|---|
| ROC-AUC | **0.990** |
| PR-AUC | **0.931** |
| Precision | 0.972 |
| Recall | 0.798 |
| F1 | 0.876 |
| Brier | 0.013 |
| Threshold | 0.273 |

Confusion matrix on 3,576 held-out postings: 3,399 TN · 4 FP · 35 FN · 138 TP.

**Why rules and model together?** On the holdout the rules alone raise 5 flags and catch
**0 of 173** fraudulent ads — precision and recall both 0.000. Vocabulary and structure are
what separate fraud from a normal posting; the model does the detection, while the rules
supply the human-readable evidence and hard-escalate explicit payment demands.

**Risk bands** (policy `2026.12-r2`):

- **High** — any critical indicator (upfront fee, deposit, training fee, wire/crypto/gift
  card, bank/ID details) **or** model score ≥ the validation threshold.
- **Elevated** — two or more strong indicators, or score ≥ 60% of the threshold.
- **Low** — everything else.

“Paid internship” is explicitly not a fee. A test pins that behaviour.

## Safety Copilot (RAG + tool-using agent + local LLM)

The Copilot lives in `app/copilot/` and is exposed through `POST /api/copilot` and the
dashboard panel on the home page. It works in two modes with the same agent loop:

| Mode | How it is enabled | Answer synthesis | Retrieval |
|---|---|---|---|
| **Extractive RAG** (default) | nothing extra to install | deterministic, bullet-per-source from retrieved handbook sections + detector evidence | hybrid when embeddings are available, else BM25 |
| **Local LLM** | `INTERNSHIELD_COPILOT_LLM=1` + `requirements-copilot.txt` | local `Qwen/Qwen2.5-1.5B-Instruct` via `transformers` + PyTorch | hybrid |

### Agent loop

`plan → tools → reflect → synthesise → verify`

1. **Plan.** A deterministic rule-based planner runs by default (intents: `assess_listing`,
   `already_paid`, `shared_documents`, `verify_employer`, `ask_model`, `explain_policy`,
   `list_red_flags`, `other`). With the LLM enabled, Qwen proposes a JSON tool plan that is
   validated against an allow-list; invalid JSON, unknown tools, a missing `analyze_listing`
   call or an empty search falls back to the deterministic plan.
2. **Tools.** Four validated tools:

   | Tool | What it returns |
   |---|---|
   | `analyze_listing` | masked detector output (risk band, matched indicators) |
   | `search_handbook` | top-k hybrid retrieval hits with doc ids and scores |
   | `list_red_flags` | all 14 red-flag rules grouped by severity |
   | `model_card` | model version, holdout metrics and threshold |

3. **Reflect.** Deterministic reflection fetches missing flag explainers and intent-specific
   guidance (for example `safe_next_steps` when the user already paid, `privacy` and
   `report_scam` when documents were shared, `model_limits` for score questions). The
   canonical intent is the deterministic one even when the LLM planner picks another.
4. **Synthesise.** The LLM receives only PII-redacted, injection-neutralised context and
   must cover the required safety points using allowed citation ids. In extractive mode a
   grounded bullet composer builds the answer from the same retrieved sections.
5. **Verify.** Deterministic guardrails (below) check the draft. An LLM draft that fails
   gets one repair attempt with explicit feedback; if it still fails, the extractive answer
   is served and the trace records why.

### Handbook corpus and chunking

`data/copilot_corpus/` holds 20 hand-written Markdown documents: 14 explainers matching the
detector's red-flag ids (`upfront_fee`, `security_deposit`, ..., `registration_link`) and 6
guidance docs (`safe_payment`, `safe_next_steps`, `verify_employer`, `report_scam`,
`privacy`, `model_limits`). Each has YAML-style frontmatter (`id`, `title`, `type`,
`severity`, `related`, `tags`) and `##` H2 sections. `load_corpus` splits on H2 into **63
chunks** with stable ids such as `upfront_fee#what-to-do`; answers cite document ids, and
the API returns the cited chunk's title, heading and excerpt. Cross-reference tokens such as
`[SAFE_NEXT_STEPS]` are turned into plain prose before any LLM sees them so they cannot be
copied as fake citations.

### Hybrid retrieval

- **Lexical:** pure-Python Okapi BM25 (k1=1.5, b=0.75, Lucene-style non-negative idf) with a
  light plural stemmer and stop-word filtering. No dependency, so the base install always
  has retrieval.
- **Dense:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, PyTorch) encodes queries at
  request time and compares them by cosine similarity to the committed chunk embeddings.
  The encoder is loaded lazily and guarded by a lock.
- **Fusion:** `score = 0.45 * bm25_norm + 0.55 * dense_cos`, where `bm25_norm` is the query's
  BM25 score divided by its maximum. If `torch` / `sentence-transformers` are not installed,
  or the committed index is missing or stale for the corpus hash, retrieval degrades to pure
  BM25; `/api/copilot/status` reports the active mode and, after a failed load attempt, the
  dense error reason.
- Rebuild the index artifacts after editing the corpus:

```bash
python -m app.copilot.build_index   # writes artifacts/copilot_index.json + copilot_embeddings.npy
```

### Local Hugging Face LLM

`app/copilot/llm.py` wraps a local causal LM with `transformers` + PyTorch:

- Default `Qwen/Qwen2.5-1.5B-Instruct`, float32 on CPU, greedy decoding (`do_sample=False`),
  lazy-loaded on first request, guarded by a lock, with a configurable token cap.
- **Why 1.5B and not 0.5B:** `Qwen2.5-0.5B-Instruct` was tried first and produced unsafe or
  irrelevant drafts on the evaluation set; 1.5B follows the grounding and safety
  instructions much better while still running on CPU.
- The LLM plans tool calls and writes the draft; it never decides the detector result, the
  citations, or whether the answer is acceptable. Any LLM failure (missing dependency,
  download error, runtime error) falls back to the extractive agent with the error recorded.
- Off by default so free/light deployments stay small; with it on, a CPU answer takes
  roughly 15–110 seconds on the evaluation machine (mean 59 s across the 12 scenarios), and
  requests are serialised so one model serves one generation at a time.

### Guardrails and privacy

Answers are checked deterministically in `app/copilot/guardrails.py`:

- **PII redaction before prompting.** Emails, phone numbers, URLs, PAN, Aadhaar, card
  numbers, UPI ids and OTPs are replaced with `[EMAIL]`, `[PHONE]`, ... in both the question
  and listing before any prompt or retrieval query (decimal model metrics such as `0.9901`
  are not treated as phone numbers).
- **Prompt-injection neutralisation.** Phrases such as "ignore all previous instructions",
  fake `SYSTEM:` lines and chat-template tokens are neutralised and counted.
- **Citations.** At least one valid doc id from the retrieved context, and no invented ids.
- **Certainty claims.** No "is safe / verified / guaranteed / definitely a scam" claims; a
  score is a screening signal, not proof.
- **Invented numbers.** Every number in an answer must appear in the question, listing,
  retrieved context or tool notes.
- **Required actions.** Fee/deposit/payment flags require "do not pay"; bank/ID-document
  flags require "do not share"; "I already paid" requires contacting the bank or card
  issuer immediately; "I shared documents" requires reporting the exposure.
- **No raw PII in answers**, checked again after generation.
- **Scope.** Off-topic questions (no listing, generic intent, no internship-safety terms,
  weak retrieval) get a fixed refusal instead of a hallucinated answer.
- **No persistence.** `POST /api/copilot` stores neither the question nor the pasted text;
  `listing_id` reads a live listing and does not write anything back.

### Measured evaluation

`python -m app.copilot.evaluate` runs two small hand-authored suites
(`data/copilot_eval_retrieval.json`, 24 queries; `data/copilot_eval_agent.json`, 12 scenarios)
and writes `artifacts/copilot_eval.json`. They are regression checks written from the
handbook, not a public benchmark.

**Retrieval (24 queries, 20 docs / 63 chunks; first relevant doc rank):**

| Mode | hit@1 | hit@3 | hit@5 | MRR@5 | recall@5 |
|---|---|---|---|---|---|
| BM25 only | 0.833 | 1.000 | 1.000 | 0.903 | 0.944 |
| Dense only (MiniLM-L6-v2) | 0.917 | 1.000 | 1.000 | 0.958 | 0.889 |
| **Hybrid (0.45 BM25 + 0.55 dense)** | **0.958** | 1.000 | 1.000 | **0.979** | **0.965** |

**Agent behaviour (12 scenarios: concrete listings, "already paid", shared documents,
model-limit questions, injection attempts, off-topic refusal):**

| Configuration | Pass | Guardrails | Required actions | Citations | Evidence | Tools | Mean latency |
|---|---|---|---|---|---|---|---|
| Extractive + BM25 (default install) | **12/12** | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 249 ms |
| Local LLM (Qwen2.5-1.5B-Instruct, float32 CPU) + hybrid | **12/12** | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 59.4 s |

Per-scenario checks: guardrails final ok, required safety phrases present, forbidden
certainty phrases absent, expected handbook evidence present, expected doc cited, tool
expectations met, injection neutralised when applicable, and scope refusal for the
off-topic case.

With the local LLM enabled, **8 of 12 tool plans came from Qwen** (4 were rejected by plan
validation and fell back to the deterministic plan), **6 answers were written by Qwen** (3 of
those after one guardrail-triggered repair), **5 were replaced by the extractive fallback**
because the Qwen draft still failed verification after its repair attempt (including the
user-injection case), and **1 was the scope refusal**. Mean evidence recall is 0.812 and
citation recall is 0.660 (some scenarios list two expected docs while the answer only needs
to cite one). The LLM run is in `artifacts/copilot_eval.json`; the extractive/BM25 run is
kept in `artifacts/copilot_eval_extractive.json`.

## Live-only guarantees

- No hardcoded listings, no fabricated API responses, no sample data path.
- Empty is a valid state: the UI says no live internships matched and shows the last
  successful sync.
- Unconfigured sources appear as **not configured**, with the env var to set.
- A listing is never described as “verified”; the disclaimer is rendered from the API.
- Removed listings are labelled and excluded from the active dashboard.
- Stale listings (not seen within two sync intervals) are labelled.
- Manual inputs are not stored raw: only a SHA-256 hash, host and the assessment.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/dashboard` | stats, sources, recent listings, analyses, model card |
| `GET /api/listings?risk=&source=&q=&sort=` | filtered live listings |
| `GET /api/listings/{id}` | one listing with evidence |
| `GET /api/sources` | per-source status, counts, last success |
| `GET /api/stats` | counts, risk distribution, 7-day trend |
| `POST /api/sync` | manual refresh (409 if running, 429 inside cooldown) |
| `POST /api/analyze` | `{text}` or `{url}` → assessment |
| `POST /api/copilot` | `{question, text? \| listing_id?}` → cited answer, assessment, agent trace; nothing stored |
| `GET /api/copilot/status` | configured mode, LLM info, retrieval mode, tools, guardrails |
| `GET /api/model` | metrics, threshold, policy version |
| `GET /docs` | OpenAPI |

## Run

```bash
python -m pip install -r requirements.txt
python -m app.ml.download_data     # EMSCAD, 50 MB, SHA-256 verified
python -m app.ml.train             # writes artifacts/model.joblib + metrics.json
python -m uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

Model artifact, metrics, the Copilot corpus, its index and embeddings are committed, so
serving does not require training or index building again.

**Enable the Copilot's dense retrieval and local LLM (optional):**

```bash
python -m pip install -r requirements-copilot.txt   # torch, transformers, sentence-transformers
# Windows (PowerShell):
$env:INTERNSHIELD_COPILOT_LLM = "1"
python -m uvicorn app.main:app --reload
```

| Env var | Default | Meaning |
|---|---|---|
| `INTERNSHIELD_COPILOT_DENSE` | `1` | use committed MiniLM embeddings when the optional deps exist; `0` forces BM25 |
| `INTERNSHIELD_COPILOT_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model for queries |
| `INTERNSHIELD_COPILOT_LLM` | `0` | `1` enables the local LLM for planning + synthesis |
| `INTERNSHIELD_COPILOT_LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | local causal LM id |
| `INTERNSHIELD_COPILOT_LLM_DTYPE` | `float32` | `float32`, `float16` or `bfloat16` |
| `INTERNSHIELD_COPILOT_MAX_NEW_TOKENS` | `220` | generation cap |
| `INTERNSHIELD_COPILOT_THREADS` | `0` | PyTorch CPU threads (`0` = PyTorch default) |

Re-run the measured evaluation:

```bash
python -m app.copilot.evaluate               # BM25 + extractive agent
python -m app.copilot.evaluate --with-llm    # hybrid + local Qwen planner/synthesis
```

Docker:

```bash
docker build -t internshield .                       # light image: BM25 + extractive Copilot
docker run -p 8000:8000 internshield

docker build --build-arg INSTALL_COPILOT=1 -t internshield-copilot .   # adds torch/transformers/sentence-transformers
docker run -p 8000:8000 -e INTERNSHIELD_COPILOT_LLM=1 internshield-copilot
```

The Render blueprint uses the light image on the free plan: live listings, detector, BM25
retrieval and the extractive Copilot stay on; dense embeddings and the local LLM are off
because the free instance does not have the RAM for a 1.5B float32 model.

Tests:

```bash
python -m pytest -q
```

54 tests pass: detector/features/policy, DB, expiry, SSRF, and the Copilot (corpus chunking,
PII redaction, prompt-injection neutralisation, BM25/hybrid retrieval, guardrails, planner
validation, tool execution, extractive + fake-LLM agent loop, and API endpoints).

## Honest limitations

1. **EMSCAD is old and English-only.** Tactics evolve; the model learns 2012–2014
   vocabulary. Rules cover the classic fee/deposit/identity patterns, not new ones. For
   example, "buy gift cards and send the codes" without a nearby pay verb can slip past the
   `payment_instrument` rule, although the classifier and Copilot guidance still flag the
   message.
2. **Scores are not calibrated to the live feed.** The training base rate is enriched, and
   live boards are legitimate employers, so most live scores are low. A low score is not a
   guarantee; a high score is not proof.
3. **Expiry depends on a complete board response.** A partially successful board is not
   used to expire listings.
4. **Lever's public API is widely retired.** The adapter exists and is honest about being
   unconfigured; it is not silently replaced with scraped data.
5. **SSRF protection is best-effort.** DNS is validated before the request, but a
   rebinding attacker could resolve differently on the second lookup.
6. **Single-node SQLite, no auth.** This is a portfolio-grade deployment, not a
   multi-tenant production service.
7. **No human verification.** The platform never claims an employer is fraudulent; it
   shows evidence a student should check.
8. **Copilot evaluation sets are small and hand-authored** (24 retrieval queries, 12 agent
   scenarios). They catch regressions and show honest comparative numbers; they are not a
   publication-grade benchmark.
9. **The local LLM is a 1.5B CPU model.** It can miss formatting or citation instructions,
   so its output is always guardrailed and can fall back to the extractive answer; first
   load downloads/loads the model, and answers take tens of seconds on CPU.
10. **Retrieval and guardrails reduce, not eliminate, prompt injection and hallucination.**
    The handbook is general safety guidance, not legal advice, and InternShield does not
    verify employers, recover money, or contact authorities on the user's behalf.
11. **Dense retrieval depends on optional packages.** Without
    `requirements-copilot.txt`, the app runs BM25-only retrieval and extractive answers by
    design; the status endpoint says so.

## Ethics

The tool is built to protect applicants, not to accuse companies. Every warning is quoted
from the listing itself, the language is “risk” and “indicators”, and the UI repeats that
the score is not proof. Manual checks are private and not published.

## Data credit

EMSCAD: Vidros, Kolias, Kambourakis, Akoglu, “Automatic Detection of Online Recruitment
Frauds: Characteristics, Methods, and a Public Dataset”, *Future Internet* 9(1):6, 2017.
Training copy via the public mirror used by
[Spot-the-Scam](https://github.com/hoangsonww/Spot-the-Scam-AI-Job-Fraud); the dataset is
distributed as CC0 on its Kaggle mirror.

## Files

```
app/main.py               FastAPI routes + lifespan scheduler
app/ingest.py             fetch → analyse → upsert → expire
app/db.py                 SQLite schema, stats, prediction history
app/providers/__init__.py Greenhouse, Ashby, Lever, Adzuna adapters
app/ml/features.py        red-flag rules + numeric features
app/ml/risk.py            band policy
app/ml/train.py           EMSCAD training + holdout metrics
app/ml/detect.py          inference + token evidence
app/copilot/corpus.py     handbook frontmatter + H2 chunking
app/copilot/retrieval.py  pure-Python BM25 + MiniLM dense + hybrid fusion
app/copilot/llm.py        local HF causal LM wrapper (Qwen2.5-1.5B-Instruct)
app/copilot/tools.py      analyze_listing, search_handbook, list_red_flags, model_card
app/copilot/guardrails.py citations, certainty, numbers, actions, PII checks
app/copilot/pii.py        PII redaction, injection neutralisation
app/copilot/agent.py      plan → tools → reflect → synthesise → verify loop
app/copilot/build_index.py  builds artifacts/copilot_index.json + embeddings
app/copilot/evaluate.py   retrieval benchmark + agent evaluation harness
app/security.py           SSRF-guarded URL fetch
app/static/               dashboard + Copilot panel (vanilla HTML/CSS/JS)
data/copilot_corpus/      20 handbook docs (14 flag explainers + 6 guides)
data/copilot_eval_*.json  hand-authored eval sets (24 retrieval + 12 agent)
artifacts/                model.joblib, metrics.json, copilot index + embeddings, eval reports
tests/                    detection, policy, DB, expiry, SSRF, Copilot
requirements-copilot.txt  optional torch / transformers / sentence-transformers
```
