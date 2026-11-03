---
title: Patch management cadence for teams without a dedicated ops group
date: 2026-09-14
---
# Patch management cadence for teams without a dedicated ops group

## Start with an inventory
You cannot patch what you do not know you run. Keep a simple inventory of servers, laptops, network devices and the major software on each, including versions. A spreadsheet is enough to start.

## Set a rhythm
A predictable monthly window for routine updates works well for small teams. Treat vulnerabilities that are known to be exploited in the wild, and anything on an internet-facing system, as out-of-band: patch them within days, not weeks.

## Test, but briefly
Apply updates to one representative machine first and wait a day. Long test cycles mean systems stay vulnerable for longer, so keep the test proportionate to the risk.

## Track exceptions
When a system cannot be patched, write down why, who accepted the risk and what compensating control is in place, such as network isolation or extra monitoring. Review exceptions every quarter.
