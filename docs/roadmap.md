# Research roadmap

These are planned improvements, not completed results or a delivery guarantee. Track concrete work through [GitHub issues](https://github.com/Laxi03/ppo-electric-drive-control/issues).

## 1. Establish a reproducible reference experiment

Freeze a documented PPO/PPO + ICM/PI or FOC comparison for each motor, including the outer/inner control architecture and baseline gains. Record commands, configuration, source revision, dependency environment and compute requirements.

Completion evidence: an independent user can reproduce the baseline and a fresh training/evaluation smoke run using public source and instructions.

## 2. Run and publish a benchmark study

Choose training budgets and separate training, validation and test seeds. Run multiple independent training seeds, retain failures, and report physical metrics with uncertainty according to the [benchmark protocol](benchmarking.md). Publish per-run evidence and reproduction instructions alongside conclusions.

Completion evidence: a results table linked to exact configurations, raw measurements and a documented aggregation method. A negative or inconclusive result still meets the reporting goal.

## 3. Improve contributor access and extensibility

Expand explanations of motor equations, units, controller interfaces and simulation limits. Add targeted regression coverage when changing dynamics or evaluation. Document how to add a controller or reference profile and run it against a frozen baseline.

Completion evidence: a worked extension example and tests that check physical or behavioral properties.

## How assistance would help

Coding assistance can help review assumptions, automate experiment bookkeeping, improve tests and explain the code. Training and evaluation require separately available compute. Generated code and scientific claims need review against equations, tests and measured evidence.
