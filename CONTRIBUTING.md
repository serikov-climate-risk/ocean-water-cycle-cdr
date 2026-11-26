# Working on this repository

## Branches and reviews

- `main` always passes the tests. Changes arrive through pull requests.
- One branch per topic (`validation/…`, `retrieval/…`, `fix/…`).
- A pull request says what changes, why, which results change and how it was
  checked. A second person reads it before it is merged.

## Before a pull request

1. `python -m pytest` passes; new behaviour has a test.
2. `python -m owcc.run` finishes; changed numbers are named in the request.
3. `python -m owcc.release` shows no new failed check.
4. Documents in `docs/` describe the new behaviour.

## Rules for results

- State the period, the region, the reference and the interval with every trend.
- Say when a reference is not independent.
- A check that has not run is reported as not run, never as passed.
- Data files are not committed. New inputs go through `owcc.fetch` or
  `owcc.ingest`, so that source and checksum are recorded.
- Keys and passwords never enter the repository.

## Issues

Use one issue per problem with the command, the message and the version. Wishes
from users are recorded with the profile and the need behind them
(`docs/user_requirements.md`).

## Versions

`version` in `pyproject.toml` and `owcc.__version__` change together. A change of
results raises at least the second number and gets a note on what changed.
