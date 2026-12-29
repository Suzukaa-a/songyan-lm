#!/usr/bin/env python3
"""Collect one independent mobile component from a restored model profile.

Usage: python scripts/package_mobile.py --profile speechM.json --assets RESTORED_ROOT --out DIR \
    --android ANDROID_BUILD --ios IOS_BUILD
For keyboard voice import: python scripts/package_mobile.py --profile speechM.json --assets RESTORED_ROOT \
    --voice-zip --editor voice.sypost --training-credits sources.txt --out voiceM.zip
Legacy research bundle: python scripts/package_mobile.py --s DIR --m DIR --assets DIR --build DIR \
    --ios DIR --android DIR --phrases phrases.sypi --mandarin DIR --out DIR
"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def validate_profile(profile):
    kind, tier = profile["component"], profile["tier"]
    if profile["format"] not in (1, 2) or kind not in ("speech", "keyboard") or tier not in ("M", "S"):
        raise ValueError("Unknown mobile model profile")
    names = {"keyboard.sym", "keyboard.syla", "spelling.sykl", "MODEL_LICENSE", "NOTICE"}
    if kind == "speech":
        names = {"mandarin.syad", "voice.syav"}
        if tier == "M":
            names.update(("voice.syat", "speech.sydr", "mandarin.syma"))
        if profile["format"] == 2:
            names.update(("MODEL_LICENSE", "NOTICE"))
    elif profile["format"] == 2:
        names.remove("MODEL_LICENSE")
        names.add("HISTORICAL_LICENSE")
    if names != set(profile["files"]):
        raise ValueError(f"Unexpected assets for {kind} {tier}")
    return kind, tier


def voice_zip(profile, open_asset, output, editor=None, *, training_credits=""):
    """Stream a licensed dictation package for the mobile importers."""
    kind, tier = validate_profile(profile)
    if kind != "speech" or profile["format"] != 2:
        raise ValueError("Use a licensed speech profile")
    appendix = ("\n\n" + training_credits.strip() + "\n").encode("utf-8") if training_credits.strip() else b""
    if profile["files"]["NOTICE"]["bytes"] + len(appendix) > 65536:
        raise ValueError("The combined NOTICE exceeds the Android import limit of 64 KiB")

    def entry(name):
        # Explicit ZipInfo keeps timestamps reproducible but overrides the
        # archive's compression setting. Both mobile importers stream DEFLATE.
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_DEFLATED
        return info

    with zipfile.ZipFile(output, "w") as archive:
        for name, item in sorted(profile["files"].items()):
            extra = appendix if name == "NOTICE" else b""
            with open_asset(item["source"]) as src, archive.open(entry(name), "w") as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
                if extra:
                    dst.write(extra)
            if archive.getinfo(name).file_size != item["bytes"] + len(extra):
                raise ValueError(f"Restore the matching asset for {name}")
        if editor is not None:
            if editor.read(8) != b"SYPT\x02\x00\x00\x00":
                raise ValueError("Select a standalone editor")
            editor.seek(0)
            with archive.open(entry("voice.sypost"), "w") as dst:
                shutil.copyfileobj(editor, dst, length=1024*1024)
        # Keep training and storage locations out of the device package.
        manifest = dict(format=2, component=kind, tier=tier, options=profile["options"],
                        editor=editor is not None)
        archive.writestr(entry("profile.json"), json.dumps(manifest, sort_keys=True))


def standalone_files(args):
    profile = json.loads(args.profile.read_text())
    kind, tier = validate_profile(profile)
    root = args.assets.resolve()
    files = {"LICENSE": ROOT/"LICENSE", "profile.json": args.profile}
    for name, item in profile["files"].items():
        path = (root/item["source"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Restore the matching asset for {name}")
        files[name] = path
    headers = ["inference", kind]
    if kind == "speech" and tier == "M":
        headers.append("dictation")
    for header in headers:
        name = f"songyan_{header}.h"
        files[name] = ROOT/"runtime/include"/name
    lib = f"libsongyan_{kind}"
    if args.android:
        files[f"android/arm64-v8a/{lib}.so"] = args.android/f"{lib}.so"
    if args.ios:
        for mode in ("device", "sim"):
            files[f"ios/{mode}/{lib}.a"] = args.ios/mode/f"{lib}.a"
    return files


def paired_files(args):
    files = {
        "songyan": args.build / "songyan",
        "songyan_mobile.h": ROOT / "runtime/include/songyan_mobile.h",
        "songyan_keyboard.h": ROOT / "runtime/include/songyan_keyboard.h",
        "songyan_speech.h": ROOT / "runtime/include/songyan_speech.h",
        "songyan_inference.h": ROOT / "runtime/include/songyan_inference.h",
        "LICENSE": ROOT / "LICENSE",
        "spelling.sykl": args.assets / "spelling.sykl",
        "pronunciations.syph": args.assets / "pronunciations/pronunciations.syph",
        "pronunciations.NOTICE": args.assets / "pronunciations/pronunciations.NOTICE",
    }
    if args.phrases:
        files["phrases.sypi"] = args.phrases
    for tier, model in (("M", args.m), ("S", args.s)):
        for name in ("keyboard.sym", "audio.syma", "MODEL_LICENSE", "NOTICE"):
            files[f"{tier}/{name}"] = model / name
        if (model/"keyboard.syla").is_file():
            files[f"{tier}/keyboard.syla"] = model/"keyboard.syla"
        if (model/"english.syen").is_file():
            files[f"{tier}/english.syen"] = model/"english.syen"
            files[f"{tier}/english.CREDITS"] = model/"english.CREDITS"
    mandarin = args.mandarin or args.m
    if args.mandarin or any((mandarin/name).is_file() for name in ("mandarin.symr","mandarin.syma","mandarin.syrg")):
        for name in ("mandarin.symr", "mandarin.syma", "mandarin.syrg"):
            files[f"M/{name}"] = mandarin/name
        for name in ("mandarin.CREDITS", "mandarin.LICENSE"):
            if (mandarin/name).is_file():
                files[f"M/{name}"] = mandarin/name
    if args.ios:
        for mode in ("device", "sim"):
            files[f"ios/{mode}/libsongyan_mobile.a"] = args.ios / mode / "libsongyan_mobile.a"
    if args.android:
        files["android/arm64-v8a/libsongyan_mobile.so"] = args.android / "libsongyan_mobile.so"
    return files


def assemble(args):
    if args.voice_zip:
        from contextlib import nullcontext
        root = args.assets.resolve()

        def open_asset(relative):
            path = (root/relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Expected a restored model below the asset directory")
            return path.open("rb")

        credits = args.training_credits.read_text(encoding="utf-8") if args.training_credits else ""
        with (args.editor.open("rb") if args.editor else nullcontext()) as editor, args.out.open("xb") as output:
            voice_zip(json.loads(args.profile.read_text()), open_asset, output, editor, training_credits=credits)
        return
    if args.profile and args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use an empty output directory for each independent model")
    files = standalone_files(args) if args.profile else paired_files(args)
    for name, path in files.items():
        dest = args.out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    print(f"{args.out}: {len(files)} files, {sum(p.stat().st_size for p in files.values())/2**20:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("s", "m", "assets", "build", "out", "profile"):
        parser.add_argument("--"+key, required=key in ("assets", "out"), type=Path)
    parser.add_argument("--phrases", type=Path)
    parser.add_argument("--mandarin", type=Path, help="Optional Mandarin reader and language gate for M")
    parser.add_argument("--android", type=Path)
    parser.add_argument("--ios", type=Path)
    parser.add_argument("--voice-zip", action="store_true", help="Package a speech model for import in the Android app")
    parser.add_argument("--editor", type=Path, help="Optional standalone .sypost for --voice-zip")
    parser.add_argument("--training-credits", type=Path, help="Append UTF-8 training sources to the original model notice")
    options = parser.parse_args()
    if (options.voice_zip and not options.profile) or ((options.editor or options.training_credits) and not options.voice_zip):
        parser.error("Use --voice-zip with --profile speechM.json or speechS.json for voice package options")
    if not options.profile and not (options.s and options.m and options.build):
        parser.error("Provide --profile, or all of --s, --m and --build")
    assemble(options)
