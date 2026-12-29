#!/usr/bin/env python3
"""Fold main-route W4 training into an existing bilingual speech checkpoint.

Usage: python scripts/fold_aed_long_transfer.py --routed routedRisk384.pt --scales scales_0286.pt \
    --calibration calEnc24.pt --out long.pt
"""
from argparse import ArgumentParser
from pathlib import Path

import torch

from songyan_omni.aed_quant import adjusted_scales, load_projection_codes


def replace_primary(original, mixed_gain, main_gain):
    """Both routes use the same signed codes. Keep the old mixed FP16 scale exactly."""
    alternate = adjusted_scales(original, mixed_gain)
    main = adjusted_scales(original, main_gain)
    # Tiny original scales can round to zero. In that case only identical zero scales are shareable.
    ratio = torch.where(main == 0, 1., alternate.float() / main.float())
    if not torch.equal(adjusted_scales(main, ratio), alternate):
        raise ValueError("Cannot preserve the mixed-speech route with these primary scales")
    return main, ratio


def delta_range(main, alternate):
    delta = alternate.view(torch.int16).int() - main.view(torch.int16).int()
    return delta.min().item(), delta.max().item()


@torch.no_grad()
def fold(routed, update, calibration):
    cross, tail = routed["cross_projections"], routed["base_tail"]
    current = update["gains"]
    if set(current) != set(cross) | set(tail):
        raise ValueError("Long-form training needs the original decoder and four acoustic blocks")
    scales = load_projection_codes(calibration)
    gains = dict(routed["gains"])
    main_tail, decoder = {}, {}
    low = high = 0
    for name, gain in current.items():
        if name in tail:
            base = scales[name][1]
            main_tail[name] = gain
            main = adjusted_scales(base, gain)
            alternate = adjusted_scales(base, gains[name])
        else:
            packed, base = cross[name]
            alternate = adjusted_scales(base, gains[name])
            main, gains[name] = replace_primary(base, gains[name], gain)
            decoder[name] = (packed, main)
        lo, hi = delta_range(main, alternate)
        low = min(lo, low)
        high = max(hi, high)
    print("Mixed scale offset range", low, high, "use SYAD", 8 if -128 <= low and high <= 127 else 6)
    spec = dict(routed["spec"], long_transfer=dict(arm=update["arm"], steps=update["step"],
                                                   schedule=update["schedule"]))
    return dict(step=routed["step"], spec=spec, vectors=routed["vectors"],
                base_tail=main_tail, gains=gains, cross_projections=decoder)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("routed", "scales", "calibration", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    load = dict(map_location="cpu", weights_only=True, mmap=True)
    packed = fold(torch.load(args.routed, **load), torch.load(args.scales, **load), args.calibration)
    with args.out.open("xb") as f:
        torch.save(packed, f)
