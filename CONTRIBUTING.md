# Contributing

Use Python 3.12 and install the project in a virtual environment with
`python -m pip install -e .`. Run `python -m unittest discover -s tests -v`
before submitting a change. The tests do not require trained models or thesis
outputs.

For simulation or controller changes, include a regression test and state which
settings changed. Keep baseline and RL comparisons matched in reference,
disturbance, and physical constraints. Do not commit generated runs, weights,
machine-local paths, private data, or third-party datasheets. Never load
checkpoints from an untrusted source.

## Useful contributions

Contributions to installation instructions, units and equations, reproducibility,
controller interfaces and targeted regression coverage are welcome. See the
[research roadmap](docs/roadmap.md) for priorities. Start with a small issue
describing the problem and a proposed change; discussion is especially useful
before altering dynamics or the experiment protocol.

For a reproducible bug report, include the source commit, Python/dependency
versions, exact command, configuration and seed, expected behavior, observed
behavior and a minimal traceback or example. Remove machine-specific paths and
private information.

For experimental claims, follow the [benchmark protocol](docs/benchmarking.md).
Label smoke tests as smoke tests, retain failed cases, and avoid conclusions
based only on reward or a single selected run. Describe what you verified in
the pull request and identify any checks you could not run.
