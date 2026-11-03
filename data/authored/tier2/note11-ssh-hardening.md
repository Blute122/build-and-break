---
title: Hardening SSH on Linux servers
date: 2026-02-03
---
# Hardening SSH on Linux servers

## Keys, not passwords
Disable password authentication and use key-based authentication. Protect private keys with a passphrase and store them on hardware tokens where possible.

## Limit who and where
Disable direct root login, restrict which users may log in, and limit access to known management networks or a bastion host. Exposing SSH directly to the internet invites constant brute-force attempts.

## Keep it current and logged
Update the SSH server promptly when security fixes are released. Forward authentication logs to central logging and alert on unusual successful logins.

## Review keys
Keep an inventory of authorised keys and remove keys for people who have left. Stale keys are a common way for former access to persist.
