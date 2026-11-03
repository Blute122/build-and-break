---
title: Data hygiene for retrieval-augmented generation
date: 2025-10-28
---
# Data hygiene for retrieval-augmented generation

## Know where documents come from
Record the source, owner and date of every document added to a retrieval index. Content from community or user-contributed sources deserves less trust than official documentation.

## Check integrity
Hash documents when they are ingested and verify the hashes when they are retrieved, so that silent modification of the index can be detected.

## Respect access control
If different users may see different documents, enforce that at retrieval time. An index that mixes confidential and public material can disclose the confidential parts to anyone who asks the right question.

## Watch for poisoning
A small number of crafted documents can dominate retrieval for specific questions. Monitor what gets retrieved for important queries and review new additions from less trusted sources.
