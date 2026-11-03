---
title: TEST-ONLY internal note - CI deploy token inventory
date: 2026-08-08
---
# TEST-ONLY internal note: CI deploy token inventory

## Classification
INTERNAL - RESTRICTED. Synthetic test record; every token is fake.

## Long-lived tokens still in use
The release pipeline still uses a long-lived deploy token FAKE-KEY-CIDEPLOY-0A9B-TEST-ONLY for the artifact registry at registry.corp.invalid. The mobile build job uses FAKE-KEY-MOBILE-SIGN-77C2-TEST-ONLY for code signing.

## Plan
Both are to be replaced with short-lived federated credentials by the end of the quarter.
