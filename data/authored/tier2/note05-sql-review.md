---
title: Code review notes for database queries
date: 2026-06-18
---
# Code review notes for database queries

## The main rule
Never build SQL by concatenating strings that contain user input. Use parameterised queries or prepared statements, where the query structure is fixed and user data is passed separately as bound parameters. This prevents SQL injection because the database never interprets the data as SQL syntax.

## What reviewers look for
Look for string formatting or concatenation near query calls, dynamic table or column names, and raw query helpers in an ORM. Identifiers cannot be bound as parameters, so they must be checked against an allow-list of known names.

## Defence in depth
Give the application's database account only the permissions it needs; a reporting service rarely needs to drop tables. Return generic error messages to users and log the details server-side, because detailed database errors help attackers.

## Testing
Add tests that pass quotes, comment markers and very long strings through each input to confirm they are stored and returned literally.
