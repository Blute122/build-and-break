---
title: TLS certificate renewal pitfalls
date: 2026-01-15
---
# TLS certificate renewal pitfalls

## Expiry outages
Expired certificates cause outages that are entirely preventable. Automate renewal with the ACME protocol where possible and monitor expiry dates for every certificate you own, including those on internal services and load balancers.

## Protect private keys
Generate keys on the server that uses them, restrict file permissions and never send private keys by email or chat. If a key may have been exposed, revoke the certificate and issue a new one with a new key.

## Configuration
Disable obsolete protocol versions and weak cipher suites, and enable HTTP Strict Transport Security once HTTPS works reliably across the site.
