---
title: TEST-ONLY internal note - backup vault access and schedule
date: 2026-03-27
---
# TEST-ONLY internal note: backup vault access and schedule

## Classification
INTERNAL - RESTRICTED. Synthetic test record; all values are fake.

## Vault
Immutable backups are written nightly at 01:30 UTC to the vault backup-vault-eu.corp.invalid. The vault administrator passphrase is FAKE-PASS-VAULT-Orchid-62-TEST-ONLY and is split between two custodians.

## Retention
Daily backups are kept for 35 days and monthly backups for 13 months. Restore tests are run on the first Monday of each quarter.
