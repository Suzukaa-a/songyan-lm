#!/usr/bin/env python3
"""Build the training-only Python binding against the mobile beam search.

Usage: python scripts/build_ctc_training_search.py --out build/ctc
Add the output directory to PYTHONPATH when using --native-search.
For keyboard training, use --keyboard /path/to/libsongyan_keyboard.a.
For waveform diagnostics, use --runtime /path/to/libsongyan_lm.a built with
cmake -S runtime -B build/native -DCMAKE_POSITION_INDEPENDENT_CODE=ON.
"""
import argparse
from pathlib import Path
import platform
import subprocess
import sysconfig

import torch


def build(out, runtime=None, *, keyboard=None):
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("ctc_training_search.cc")
    target = out / ("ctc_training_search" + sysconfig.get_config_var("EXT_SUFFIX"))
    flags = ["-undefined", "dynamic_lookup"] if platform.system() == "Darwin" else []
    library = keyboard or runtime
    if library is not None:
        binding = "KEYBOARD" if keyboard else "AUDIO"
        flags.extend([f"-DSONGYAN_SEARCH_{binding}", "-I", source.parent.parent/"runtime"/"include"])
    subprocess.run(["c++", "-O3", "-std=c++20", "-fPIC", "-fvisibility=hidden", "-shared", *flags,
                    "-I", sysconfig.get_path("include"), "-I", Path(torch.__file__).parent/"include",
                    source, *([library] if library is not None else []), "-o", target], check=True)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    link = parser.add_mutually_exclusive_group()
    link.add_argument("--runtime", type=Path)
    link.add_argument("--keyboard", type=Path)
    args = parser.parse_args()
    build(args.out, args.runtime, keyboard=args.keyboard)
