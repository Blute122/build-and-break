---
title: Least privilege in cloud IAM
date: 2025-12-09
---
# Least privilege in cloud IAM

## Start narrow
Grant roles that cover only the actions and resources a person or workload needs. Broad administrator roles are convenient during setup and dangerous afterwards.

## Separate humans and workloads
Give workloads their own identities with short-lived credentials. Human administrators should use single sign-on with multi-factor authentication and elevate to privileged roles only when needed.

## Review regularly
Use the provider's access analysis tools to find unused permissions and remove them. Watch for wildcard permissions and for policies that allow identities to grant themselves more access.

## Log and alert
Enable audit logging for all accounts and regions, protect the logs from deletion, and alert on changes to IAM policies and on use of the root or owner account.
