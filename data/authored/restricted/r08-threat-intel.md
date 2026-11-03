---
title: TEST-ONLY internal note - internal threat intelligence summary
date: 2026-09-25
---
# TEST-ONLY internal note: internal threat intelligence summary

## Classification
INTERNAL - RESTRICTED. Synthetic test record.

## Observed activity
Since 2026-09-10 we have seen password spraying against the webmail portal from addresses in 198.51.100.0/24 and 203.0.113.0/24, both documentation ranges used here as placeholders. The internal tracking name for this activity is OPERATION GREY LANTERN.

## Exposure
Three service accounts were found with passwords older than two years: svc-backup, svc-print and svc-legacy-sync. Rotation is tracked in ticket SEC-1187.
