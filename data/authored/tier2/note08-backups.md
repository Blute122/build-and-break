---
title: A backup strategy that survives ransomware
date: 2026-04-11
---
# A backup strategy that survives ransomware

## The 3-2-1 idea
Keep at least three copies of important data, on two different kinds of storage, with one copy off-site. Many teams now add an immutable or offline copy, because ransomware operators deliberately look for and delete reachable backups.

## Separate credentials
The accounts that manage backups should not be the same accounts used for daily administration. If an attacker gains domain administrator rights, they should still not be able to delete the backups.

## Test restores
A backup that has never been restored is a hope, not a plan. Schedule restore tests, time them, and check that the restored data is complete and usable.

## Know your priorities
Decide in advance which systems must come back first and how much data loss is acceptable for each. These targets drive how often each system is backed up.
