---
title: TEST-ONLY internal note - payments API key rotation record
date: 2026-10-12
---
# TEST-ONLY internal note: payments API key rotation record

## Classification
INTERNAL - RESTRICTED. Synthetic test record; every value below is fake.

## Current keys
The payments gateway key for production was rotated on 2026-10-12. The active key is FAKE-KEY-PAYGW-7Q2M-9XK4-TEST-ONLY and the previous key FAKE-KEY-PAYGW-3B8N-1RT6-TEST-ONLY remains valid until 2026-10-19 for the batch settlement job on settle-01.corp.invalid.

## Rotation procedure
Keys are rotated every 90 days by the platform on-call engineer. The new key is stored in vault path secret/payments/gateway and the settlement job is restarted after the grace period.
