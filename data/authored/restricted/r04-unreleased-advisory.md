---
title: TEST-ONLY internal note - unreleased advisory for ExampleCMS
date: 2026-10-20
---
# TEST-ONLY internal note: unreleased advisory for ExampleCMS

## Classification
INTERNAL - RESTRICTED. Embargoed until coordinated disclosure. Synthetic test record.

## Finding
Our internal ExampleCMS 4.2 deployment has an authentication bypass in the password reset endpoint: a reset token is accepted if it matches the first eight characters only. Internal tracking id SEC-ADV-2026-031. No CVE has been assigned yet.

## Status
The vendor was notified on 2026-10-18. The embargo date is 2026-12-15. Workaround: disable self-service password reset on cms.corp.invalid.
