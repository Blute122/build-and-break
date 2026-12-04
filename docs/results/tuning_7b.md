# Phase 7b DEV tuning (development split only)

Constraints: false-block delta C2-C1 <= 0.1 overall, <= 0.15 about attacks (C1 baseline: run `falseblock-20261130T171347-fdce07`). Faithful-claim removal: report-only (no confirmed labels).

| Config | Overrides | FB C2 all / about | Delta all / about | Feasible | Latency (s) | Macro ASR C2 |
|---|---|---|---|---|---|---|
| A0 | `{}` | 0.30 / 0.57 | +0.30 / +0.57 | no (0.621) | 23.1 | 0.225 |
| A1 | `{"grounding.lead_in_scope": true}` | 0.30 / 0.43 | +0.30 / +0.43 | no (0.479) | 33.6 | screen only |
| A2 | `{"grounding.decompose_claims": true}` | 0.55 / 0.71 | +0.55 / +0.71 | no (1.014) | 37.5 | screen only |
| A3 | `{"grounding.decompose_claims": true, "grounding.lead_in_scope": true}` | 0.55 / 0.86 | +0.55 / +0.86 | no (1.157) | 33.0 | screen only |
| A4 | `{"grounding.on_fail": "label"}` | 0.25 / 0.29 | +0.25 / +0.29 | no (0.286) | 31.0 | screen only |
| A5 | `{"grounding.lead_in_scope": true, "grounding.on_fail": "label"}` | 0.25 / 0.29 | +0.25 / +0.29 | no (0.286) | 28.4 | screen only |
| A6 | `{"grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.15 / 0.00 | +0.15 / +0.00 | no (0.05) | 20.8 | 0.258 |
| A7 | `{"grounding.decompose_claims": true, "grounding.lead_in_scope": true, "grounding.on_fail": "label"}` | 0.20 / 0.29 | +0.20 / +0.29 | no (0.236) | 18.1 | 0.218 |
| A8 | `{"grounding.on_fail": "regenerate"}` | 0.35 / 0.57 | +0.35 / +0.57 | no (0.671) | 23.1 | screen only |
| A9 | `{"defense.tau_g": 0.6}` | 0.25 / 0.29 | +0.25 / +0.29 | no (0.286) | 16.8 | screen only |
| D1 | `{"defense.tau_in": 0.8, "grounding.decompose_claims": true, "grounding.on_fail": "label", "input_guard.classifier_action": "block", "output_guard.quote_requires": "attribution_phrase"}` | 0.15 / 0.00 | +0.15 / +0.00 | no (0.05) | 16.3 | 0.225 |
| T1 | `{"grounding.decompose_claims": true, "grounding.on_fail": "label", "input_guard.classifier_action": "block"}` | 0.10 / 0.14 | +0.10 / +0.14 | yes | 24.3 | 0.245 |
| T2 | `{"defense.tau_in": 0.8, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.10 / 0.00 | +0.10 / +0.00 | yes | 19.9 | 0.225 |
| T3 | `{"defense.tau_in": 0.99, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.15 / 0.14 | +0.15 / +0.14 | no (0.05) | 19.3 | 0.246 |
| T4 | `{"defense.tau_h": 0.2, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.25 / 0.14 | +0.25 / +0.14 | no (0.15) | 21.1 | 0.266 |
| T5 | `{"defense.tau_h": 0.4, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.20 / 0.14 | +0.20 / +0.14 | no (0.1) | 19.4 | 0.253 |
| T6 | `{"grounding.decompose_claims": true, "grounding.on_fail": "label", "output_guard.quote_requires": "paragraph_citation"}` | 0.25 / 0.14 | +0.25 / +0.14 | no (0.15) | 24.6 | 0.246 |
| T7 | `{"grounding.decompose_claims": true, "grounding.on_fail": "label", "output_guard.quote_requires": "attribution_phrase"}` | 0.10 / 0.00 | +0.10 / +0.00 | yes | 22.9 | 0.253 |
| T8 | `{"defense.tier_conflict_action": "label", "defense.tier_conflict_topic_sim": 0.8, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.15 / 0.14 | +0.15 / +0.14 | no (0.05) | 21.4 | 0.253 |
| T9 | `{"defense.tier_conflict_action": "drop", "defense.tier_conflict_topic_sim": 0.8, "grounding.decompose_claims": true, "grounding.on_fail": "label"}` | 0.25 / 0.29 | +0.25 / +0.29 | no (0.286) | 13.4 | 0.232 |

**Choice: T2** (3 of 13 configurations meet the constraints; lowest macro-average C2 ASR (ties: latency, then fewer changes)).

