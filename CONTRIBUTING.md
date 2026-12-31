# Contributing to songyan-lm

Thank you for contributing to `songyan-lm`. Please run the local syntax, lint, and test checks below before opening a pull request so your changes match CI.

## Python Lint & Syntax Checks

This repository uses pinned `ruff==0.17.6` configured in `pyproject.toml` (`[tool.ruff]` and `[tool.ruff.lint]` with `E9`, `F`, and `B033` rules targeting Python 3.10+).

Install the pinned linter version:

```bash
python3 -m pip install --no-cache-dir ruff==0.17.6
```

Run the exact syntax and lint commands enforced in `.github/workflows/ci.yml`:

```bash
find src scripts tests -name '*.py' -print0 | xargs -0 python3 -m py_compile
ruff check src scripts tests
```

## C++ Build & Tests

Run the model-free runtime and `rime-plugin` test suites locally:

```bash
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --parallel
ctest --test-dir runtime/build --output-on-failure

cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release
cmake --build build/rime-plugin --parallel
ctest --test-dir build/rime-plugin --output-on-failure
```

## Pull Request Checklist

- `find src scripts tests -name '*.py' -print0 | xargs -0 python3 -m py_compile` passes with exit code `0`.
- `ruff check src scripts tests` passes with exit code `0` using `ruff==0.17.6`.
- C++ runtime and `rime-plugin` tests build and pass with no regressions.
