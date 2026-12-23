---
id: model_limits
title: What InternShield scores mean — and what they do not mean
type: guidance
flags:
related: verify_employer, personal_email, messaging_only, urgency, no_interview
tags: score, model, limits, calibration, base-rate, proof
---
# What InternShield scores mean — and what they do not mean

InternShield combines a TF-IDF logistic-regression classifier trained on EMSCAD job
postings with 14 narrow red-flag rules. The model was trained on 17,880 postings and scored
once on 3,576 held-out postings: 0.990 ROC-AUC, 0.931 PR-AUC, 97.2% precision and 79.8%
recall at the validation-selected threshold. Those numbers describe the EMSCAD holdout, not
the live feed.

A risk score is a **screening signal, not proof**. EMSCAD is old and English-only, its 4.8%
fraud rate is enriched, and live employer boards have a much lower base rate. A low score
does not guarantee safety; a high score does not prove fraud. The rules supply readable
evidence, while the model catches vocabulary and structure patterns the rules miss.

## What to do

- Treat the score as a reason to pause and verify, never as a clearance or a verdict.
- Read the quoted evidence and reasons alongside the score.
- Always verify the employer independently using [VERIFY_EMPLOYER].
- Do not accept an offer or pay money solely because the score is low.

## Limits

The score is not calibrated to the live feed, and InternShield does not verify employers.
For weak signals such as [PERSONAL_EMAIL], [MESSAGING_ONLY], [URGENCY] or [NO_INTERVIEW],
context matters. The tool exists to protect applicants, not to accuse companies.
