# InternShield

**Live internship discovery with explainable scam screening.**

InternShield pulls currently published internships from employer job boards, runs every
description through a trained ML detector, and shows the exact evidence behind each risk
score. It refreshes on a schedule, can be refreshed by hand, and never shows a sample
listing as if it were live.

![Dashboard](docs/dashboard.png)

**Live sources:** Greenhouse and Ashby (public, keyless). Lever and Adzuna adapters are
implemented but report **not configured** unless you supply sites/keys. There is no mock
mode and no seeded data.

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
                          FastAPI ─────────────────┴──► live dashboard (poll)
                             └── /api/analyze ──► URL fetch (SSRF guard) or pasted text
```

- `app/providers/` — one adapter per API, same normalised `Job` shape.
- `app/ml/` — features, risk policy, training, inference.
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
| `GET /api/model` | metrics, threshold, policy version |
| `GET /docs` | OpenAPI |

## Run

```bash
python -m pip install -r requirements.txt
python -m app.ml.download_data     # EMSCAD, 50 MB, SHA-256 verified
python -m app.ml.train             # writes artifacts/model.joblib + metrics.json
uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

Model artifact and metrics are committed, so serving does not require training again.

Docker:

```bash
docker build -t internshield .
docker run -p 8000:8000 internshield
```

Tests:

```bash
python -m pytest -q
```

## Honest limitations

1. **EMSCAD is old and English-only.** Tactics evolve; the model learns 2012–2014
   vocabulary. Rules cover the classic fee/deposit/identity patterns, not new ones.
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
app/security.py           SSRF-guarded URL fetch
app/static/               dashboard (vanilla HTML/CSS/JS)
artifacts/                model.joblib + metrics.json
tests/                    detection, policy, DB, expiry, SSRF
```
