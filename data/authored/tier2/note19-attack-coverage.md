---
title: Using ATT&CK to map detection coverage
date: 2025-08-06
---
# Using ATT&CK to map detection coverage

## The idea
MITRE ATT&CK lists adversary tactics and techniques. Mapping your detections to techniques shows which behaviours you can see and which you cannot.

## How to start
Pick a handful of techniques that are common in intrusions relevant to you, for example phishing for initial access, command and scripting interpreters for execution, and valid accounts for persistence. For each, write down which log source would show it and whether an alert exists.

## Avoid false comfort
A coloured matrix is not the same as protection. One detection rule for a technique rarely covers all its variants; test detections with safe simulations and record what was actually caught.
