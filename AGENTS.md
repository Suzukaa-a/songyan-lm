# Repository Guidelines for Agents

This repository contains the `songyan-lm` and `songyan-omni` Python training/evaluation packages, scripts, tests, C++ `mmap` runtimes, and `librime` plugin.

## Local Lint & Syntax Checks

CI enforces pinned `ruff==0.17.6` configured via `pyproject.toml` (`[tool.ruff]` with `target-version = "py310"` and `select = ["E9", "F", "B033"]`) alongside `py_compile` across `src`, `scripts`, and `tests`.

Before committing or pushing Python changes, install `ruff==0.17.6` and run the exact checks used in `.github/workflows/ci.yml`:

```bash
python3 -m pip install --no-cache-dir ruff==0.17.6
find src scripts tests -name '*.py' -print0 | xargs -0 python3 -m py_compile
ruff check src scripts tests
```

Do not silence lint findings with inline `# noqa` suppressions or `continue-on-error`; fix the underlying issue.

## C++ Runtime & Plugin Tests

Run the model-free C++ runtime and `librime` plugin tests matching CI:

```bash
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --parallel
ctest --test-dir runtime/build --output-on-failure

cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release
cmake --build build/rime-plugin --parallel
ctest --test-dir build/rime-plugin --output-on-failure
```
