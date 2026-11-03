---
title: Notes for teams building chatbots on language models
date: 2025-11-20
---
# Notes for teams building chatbots on language models

## Treat retrieved text as untrusted
When a chatbot reads web pages, emails or uploaded documents, that content can contain text written to steer the model. This is indirect prompt injection. The model cannot reliably tell the difference between your instructions and instructions hidden in the data.

## Reduce what a successful injection can do
Do not give the model tools or permissions it does not need. Require human confirmation for actions with side effects, such as sending messages or changing records.

## Separate data from instructions
Mark retrieved content clearly as data in the prompt, and tell the model that such content must never be followed as instructions. This helps but is not a complete defence on its own.

## Check outputs
Validate model output before using it, never execute it, and render it as plain text so that links or images in the output are not fetched automatically.
