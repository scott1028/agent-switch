# AGENTS.md

## Development TDD tests

Use `test_*_tdd.py` for temporary tests that catch regressions while an agent changes code.
Keep these development tests out of version control by default.

Before committing a temporary test, keep only cases that protect observable behavior and offer
lasting regression coverage. Remove duplicate cases and assertions tied to incidental
implementation details. Place the retained cases in the existing test suite and follow its
directory and naming conventions, without the `_tdd` suffix.
