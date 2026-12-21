# Project Rules for OpenCode

- **Safety First:** Never touch or modify real user data in `~/.aether-cli/`. Always run tests inside a temporary directory (`tmp_path` or `tempfile`).
- **Verification:** After every code edit, run `ruff check .` (to catch missing imports/syntax errors) and `pytest` (if tests exist) before finishing.
- **Minimal Changes:** Only modify the files explicitly requested. Do not overwrite unrelated modules or refactor working code unless asked.
- **Style & Stack:** Python 3, offline-first architecture, atomic JSON writes (`tmp + fsync + os.replace`), strict `0700`/`0600` file permissions.
