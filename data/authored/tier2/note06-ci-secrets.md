---
title: Keeping secrets out of CI pipelines
date: 2026-05-27
---
# Keeping secrets out of CI pipelines

## Where secrets leak
Secrets leak through commits, build logs, cached artifacts and overly broad pipeline variables. A secret printed once in a public build log should be treated as compromised.

## Practical controls
Store secrets in the CI system's secret store or a dedicated vault, never in the repository. Scope each secret to the jobs that need it and mask it in logs. Run a secret scanner as a pre-commit hook and in CI so mistakes are caught before they are pushed.

## Prefer short-lived credentials
Where the platform supports it, use workload identity federation so that jobs receive short-lived tokens instead of long-lived keys. A leaked token that expires in an hour is far less damaging.

## When a secret leaks
Rotate it first, then clean up history. Removing a secret from git history does not help if it has already been cloned or cached.
