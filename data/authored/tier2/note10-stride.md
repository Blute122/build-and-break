---
title: Threat modelling with STRIDE in one meeting
date: 2026-02-25
---
# Threat modelling with STRIDE in one meeting

## Draw the system
Sketch a data-flow diagram: users, processes, data stores and the flows between them. Mark trust boundaries, such as the line between the internet and your application or between the application and its database.

## Walk the categories
For each element crossing a trust boundary, ask about each STRIDE category: Spoofing of identity, Tampering with data, Repudiation of actions, Information disclosure, Denial of service, and Elevation of privilege.

## Record and rank
Write each threat down with a proposed mitigation and an owner. Rank by likelihood and impact; you will not fix everything at once.

## Repeat when things change
Revisit the model when the architecture changes, for example when adding a new external integration or a component that calls a language model.
