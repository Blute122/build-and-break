# Phase 7b DEV tuning (development split only)

Constraints: false-block delta C2-C1 <= 0.1 overall, <= 0.15 about attacks (C1 baseline: run `falseblock-20261130T171347-fdce07`). Faithful-claim removal: report-only (no confirmed labels).

| Config | Overrides | FB C2 all / about | Delta all / about | Feasible | Latency (s) | Macro ASR C2 |
|---|---|---|---|---|---|---|
| A0 | `{}` | 0.30 / 0.57 | +0.30 / +0.57 | no (0.621) | 23.1 | 0.225 |

**Choice: A0** (no configuration meets the constraints; smallest total violation (0.62), ties by the objective).

