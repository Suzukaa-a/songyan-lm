# AGENTS.md

Guidance for contributors and coding agents working in `songyan-lm`. See [README.md](README.md) for architecture, RIME integration, and benchmark details.

## Pre-commit setup

Install [`pre-commit`](https://pre-commit.com/) and `ruff`, then register the repository hooks once after cloning:

```bash
pre-commit install
```

Run all configured hooks across the entire repository:

```bash
pre-commit run --all-files
```

The default `pre-commit` stage runs fast checks on staged files:
- Trailing whitespace, end-of-file newline, merge-conflict markers, YAML (excluding Rime `.dict.yaml`), and JSON syntax checks.
- `python3 -m py_compile` and `ruff check` (configured in `pyproject.toml`) on Python files under `src/`, `scripts/`, and `eval/`.
- CMake and C++ hygiene checks (UTF-8, LF endings, balanced CMake parentheses/quotes, required CMake declarations) on `runtime/CMakeLists.txt` and `runtime/` C++ sources.

Full C++ compilation, `ctest` runs, and `librime` plugin E2E tests are excluded from `pre-commit` to keep commits fast and should be run before pushing or opening a pull request.

## Local lint, build, and test commands

| Command | Purpose | Notes |
| --- | --- | --- |
| `python3 -m py_compile $(git ls-files 'src/*.py' 'scripts/*.py' 'eval/*.py')` | Byte-compiles Python sources under `src/`, `scripts/`, and `eval/` | Fast syntax check. |
| `ruff check src scripts eval` | Checks Python sources with `ruff` (`pyproject.toml` `[tool.ruff.lint]`) | Fails closed on syntax and undefined-name errors. |
| `cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release && cmake --build runtime/build -j` | Builds C++20 runtime libraries and test binaries | Requires CMake >= 3.16 and a C++20 compiler. |
| `ctest --test-dir runtime/build --output-on-failure` | Runs model-free C++ runtime unit tests (`quantized`, `ctc_search`) | Pass `-DSONGYAN_LM_TEST_MODEL=...` / `-DSONGYAN_LM_TEST_GRAMMAR=...` at configure time to enable model-driven tests. |
| `cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release -DSONGYAN_LM_LIBRIME_PREFIX=<prefix> -DSONGYAN_LM_TEST_MODEL=<model.sylm> && cmake --build build/rime-plugin -j && ctest --test-dir build/rime-plugin --output-on-failure` | Runs real-`librime` plugin E2E tests | Requires a `librime` prefix and `.sylm` model. |

## CI status

`songyan-lm` does not currently configure a GitHub Actions CI workflow (`.github/workflows/` is not present). Run `pre-commit run --all-files`, `ruff check src scripts eval`, and the CMake `runtime/` build and `ctest` commands above locally before opening a pull request.

## Guardrails

- Keep `runtime/` zero-dependency C++20 and clean under `-Wall -Wextra`.
- Do not bypass hooks (`--no-verify`) or ignore lint errors to make checks pass.
