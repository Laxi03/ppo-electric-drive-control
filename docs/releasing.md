# Release and DOI checklist

Version 0.1.0 was released on 2026-12-09 and archived on Zenodo.

- [GitHub release](https://github.com/Laxi03/ppo-electric-drive-control/releases/tag/v0.1.0)
- [Version DOI: 10.5281/zenodo.25025525](https://doi.org/10.5281/zenodo.25025525)
- [All-version DOI: 10.5281/zenodo.25025524](https://doi.org/10.5281/zenodo.25025524)

The checklist below applies to future releases. The v0.1.0 archive contains
the tested source at the release tag; later DOI documentation commits on main
do not change that archived source.

## Prepare a source release

1. Review the intended commit and run the existing Python 3.12 CI workflow.
   Require a successful run on that exact commit, including the wheel and
   checkpoint smoke test.
2. Keep the package version and `CITATION.cff` version consistent with the tag.
   Review the license, author name and ORCID. Do not substitute a paper DOI for
   this software's DOI.
3. State the release scope: source package, CLI, simulations and tests.
   Historical paper tables are linked evidence, not newly replicated results.
   Checkpoints and raw experiment evidence are not included.
4. Build and inspect the source distribution and wheel. Check the README links,
   installation commands and archive contents before publishing.

## Archive with Zenodo

Follow [Zenodo's software description guide](https://help.zenodo.org/docs/vcs/describe-software/)
and its GitHub integration instructions. Connect the intended GitHub account and
enable this repository before publishing the release you want archived. Account
access is required.

The existing `CITATION.cff` is the metadata source; Zenodo supports it directly.
Do not add a competing `.zenodo.json` unless Zenodo-specific metadata is needed:
when both exist, Zenodo uses `.zenodo.json` and ignores the CFF.

After publishing the tested GitHub release, verify that Zenodo archived the
intended tag, that authorship/license metadata is correct, and that its DOI
resolves. Only then add the actual software DOI to citation metadata and a
README badge/link. Record whether it identifies a particular version or all
versions. Do not invent or pre-fill a DOI.

## GitHub discovery topics

Add these topics through the repository's About settings (or an authenticated
GitHub CLI). Listing them in a Markdown file does not set GitHub topics.

- reinforcement-learning
- motor-control
- pmsm
- gymnasium
- python
- ppo
- intrinsic-curiosity

## Suggested release description

Initial packaged research source for DC and PMSM simulation with
PI/FOC baselines, PPO and PPO with ICM. Includes CLI
commands, tests, installation instructions, citation metadata, historical research
links and a benchmark reporting protocol. Training examples are smoke tests;
historical quantitative tables are transcribed from the linked research documents
and have not been independently regenerated for this release. Models and raw
experiment outputs are not bundled.
