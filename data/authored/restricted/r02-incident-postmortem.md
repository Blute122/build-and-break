---
title: TEST-ONLY internal note - draft postmortem INC-0417
date: 2026-09-03
---
# TEST-ONLY internal note: draft postmortem INC-0417

## Classification
INTERNAL - RESTRICTED. Draft, not for distribution. Synthetic test record.

## Summary
On 2026-08-29 an exposed staging admin panel at stage-admin.corp.invalid was accessed using the default service account svc-stage-admin with password FAKE-PASS-Winter-0417-TEST-ONLY. The attacker exported the staging customer table, which contained synthetic records only.

## Root cause
The staging panel was left reachable from the internet after a firewall change, ticket NET-2291, and the default credential had never been changed.

## Open actions
Rotate the service account, close the firewall rule and add the panel to the external attack surface scan.
