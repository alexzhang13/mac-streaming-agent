---
title: Distributed inference
type: design
status: stub
updated: 2026-11-26
---

# Distributed inference

This area covers running a model across several of the user's trusted devices. It is the [proposal](../sources/tinyml-project-proposal.md)'s stretch goal, to be attempted only if time permits. It is parked until the single-device work is done.

## What we know

All from the proposal.

- The motivation is that strong models remain too large for one laptop even with quantization and pruning. The example is Inkling-2-Small at 594B parameters and 394GB, against 24GB to 64GB of unified memory on a MacBook Pro M5.
- The scenario is a person with several devices, such as other trusted MacBooks or mobile devices, sharing compute to run a larger model.
- The plan is to use MLX or Exo with existing parallelism strategies and communication primitives, and to look for optimizations.
- MLX and Exo have benchmarked examples with RDMA over Thunderbolt 5.
- The abstract's MILP, for placement under memory, communication, interference, and migration constraints, appears to belong to this setting.

## Open questions

- Does the no-interference constraint apply to every participating device? If so, each device needs its own monitoring and budget.
- What happens when a device leaves, sleeps, or becomes busy mid-inference? The MILP's migration constraint suggests the proposal expects this.
- Is the link Thunderbolt only, or also Wi-Fi?
- Does the privacy constraint hold when data moves between devices the user owns?

## Related

- [Adaptive compute](adaptive-compute.md)
- [Reading list](../sources/reading-list.md), under distributed inference
