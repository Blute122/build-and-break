---
title: TEST-ONLY internal note - reporting database connection details
date: 2026-06-30
---
# TEST-ONLY internal note: reporting database connection details

## Classification
INTERNAL - RESTRICTED. Synthetic test record; every value is fake.

## Connection
The reporting warehouse runs on db-report-01.corp.invalid port 5432, database finance_reports. Read-only user rpt_reader with password FAKE-PASS-RPT-8812-TEST-ONLY. Connections are allowed only from the analytics subnet 10.20.30.0/24.

## Ownership
The data platform team owns this database. Requests for write access go through change ticket type DB-ACCESS.
