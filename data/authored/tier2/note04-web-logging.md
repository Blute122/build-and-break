---
title: Logging basics for small web applications
date: 2026-07-30
---
# Logging basics for small web applications

## What to log
Log authentication events (success, failure, lockout, password reset), authorisation failures, input validation failures, administrative actions and changes to security settings. Include a timestamp in UTC, the user or session identifier, the source address and a request identifier.

## What not to log
Never log passwords, session tokens, full payment card numbers or secret keys. Be careful with request bodies, which often contain personal data.

## Make logs useful
Use a structured format such as JSON so logs can be searched. Send them to a central place the application cannot modify, so an attacker who compromises the application cannot erase their tracks. Set retention according to your legal obligations.

## Alert on a few things
Start with a small number of alerts that matter: bursts of failed logins, logins from new countries for administrators, and errors from the authorisation layer. Too many alerts are ignored.
