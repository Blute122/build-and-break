---
title: Container image hygiene
date: 2026-05-02
---
# Container image hygiene

## Small images
Start from a minimal base image and install only what the application needs. Fewer packages mean fewer vulnerabilities to track and a smaller attack surface.

## Pin and scan
Pin base images by digest rather than a moving tag, rebuild regularly to pick up fixes, and scan images in CI. A scan finding is a prompt to rebuild or upgrade, not just a report to file.

## Run as non-root
Configure the container to run as an unprivileged user, drop Linux capabilities that are not required and mount the root filesystem read-only where possible. Avoid privileged containers and mounting the container runtime socket, both of which can allow escape to the host.

## Keep secrets out of layers
Anything written in an image layer can be recovered later, even if a later layer deletes it. Inject secrets at runtime instead.
