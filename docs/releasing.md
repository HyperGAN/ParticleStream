# Releasing ParticleStream

The [release workflow](../.github/workflows/release.yml) tests the installed
wheel on pull requests to `develop` and `master`. Publishing a stable GitHub
release starts the same checks on the tag. A separate job publishes the two
tested files to PyPI.

## Trusted Publishing

The [PyPI publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
for `particlestream` uses GitHub owner `HyperGAN`, repository `ParticleStream`,
workflow `release.yml` and environment `pypi`. For the first upload, the PyPI
project owner can [register a pending publisher](https://pypi.org/manage/account/publishing/).
The workflow requests a short-lived credential through GitHub OIDC.

## Release checklist

1. Update the version in `pyproject.toml`, the [changelog](../CHANGELOG.md)
   and any versioned install links. For a ParticleGAN upgrade, check the
   stream defaults, Colab pin and migration notes. Keep the recorded engine
   versions on historical benchmark results.
2. Merge the tested changes into `develop`. Review the `develop` to `master`
   pull request and merge it once its checks pass. Tag that merge with
   `v` followed by the package version and publish a GitHub release for the tag.
3. Download the release run's `distributions` artifact. Verify both files with
   `python -m twine check --strict`, then attach them and their SHA-256 sums
   to the GitHub release. Compare the hashes with PyPI and install the public
   wheel in a fresh environment. Run `particlestream --version`, then
   `particlestream bootstrap` and `particlestream validate` in an empty directory.
4. Fast-forward `develop` to the release, open the next changelog section
   and create the next draft pull request into `master` with a link to the
   [current leaderboard](https://github.com/HyperGAN/ParticleStream/blob/develop/reports/forge/technique-inventory.md).

If PyPI reports `invalid-publisher`, check the project, repository, workflow
filename and environment above. After correcting the registration, rerun
the failed publishing job on the same release run to reuse its tested files.
