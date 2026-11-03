---
title: Lessons from rolling out multi-factor authentication
date: 2026-08-22
---
# Lessons from rolling out multi-factor authentication

## Phase it
Start with administrators and anyone with access to finance or source code, then extend to everyone. Announce dates in advance and run drop-in help sessions.

## Prefer phishing-resistant factors
Hardware security keys and platform authenticators based on FIDO2/WebAuthn resist phishing because the credential is bound to the site's origin. One-time codes and push approvals are much better than passwords alone but can still be relayed by a phishing site or approved by a tired user.

## Watch for push fatigue
Attackers who already have a password may send repeated push prompts hoping the user approves one. Number matching and rate limits on prompts reduce this risk. Teach users to report unexpected prompts.

## Plan recovery
Lost devices are the main support burden. Decide in advance how identity is verified before a factor is reset, because the reset process is itself an attack path.
