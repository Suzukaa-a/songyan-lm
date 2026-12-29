# AGENTS.md

This file documents the local build, test, and lint commands that match `.github/workflows/ci.yml`.
Run these checks before opening or updating a pull request.

## C++ Runtime (Model-Free Build & Tests)

Builds `songyan_lm`, `test_runtime`, `test_runtime_edge`, `test_grammar`, and the model-free `ctest` targets (`quantized`, `ctc_search`):

```bash
cmake -S runtime -B runtime/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build runtime/build --parallel
ctest --test-dir runtime/build --output-on-failure
```

To match a specific CI compiler leg on Linux, pass `-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++` or `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`. Omit `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` if `ccache` is not installed locally.

## Rime Plugin Unit Tests (Model-Free)

Builds and runs the standalone `librime`-free `test_typo` unit test. End-to-end tests (`e2e_rerank`, `e2e_privacy`, `e2e_typo`) are intentionally skipped with exit code `77` when `SONGYAN_LM_LIBRIME_PREFIX` and `SONGYAN_LM_TEST_MODEL` are not provided:

```bash
cmake -S rime-plugin -B build/rime-plugin \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build/rime-plugin --parallel
ctest --test-dir build/rime-plugin --output-on-failure
```

## Python Syntax & Lint Checks

Runs lightweight static verification on `src/` and `scripts/` without installing `torch` or other GPU dependencies from `pyproject.toml`:

```bash
find src scripts -name '*.py' -print0 | xargs -0 python3 -m py_compile
ruff check --select E9,F63,F7,F82 src scripts
```

If `ruff` is not installed locally, install it standalone with `python3 -m pip install ruff`.

## Guardrails

- Do not download model weights (`*.sylm`, `*.sygr`, `*.syad`, `*.sypost`) in CI or commit them to git.
- Keep `e2e_rerank`, `e2e_privacy`, and `e2e_typo` skipped via exit code `77` when `librime` and model files are absent.
- Do not disable compiler warnings or relax lint rules to make checks pass.
