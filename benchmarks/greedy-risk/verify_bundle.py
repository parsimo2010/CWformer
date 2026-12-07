"""Verify the standalone ZIP's code and replay two complete real sender-handoff windows."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/greedy-risk/final"))
    p.add_argument(
        "--python", type=Path, required=True, help="Isolated deployment interpreter"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    bundle = root / "cwformer-field-greedy-standalone.zip"
    lockfile = root / "frozen/confirmation-lock.json"
    lock = read(lockfile)
    cases, modules = [], {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(bundle) as archive:
        dest = Path(tmp)
        archive.extractall(dest)
        if (
            sha(dest / "configuration-lock.json") != sha(lockfile)
            or sha(dest / "cwformer-field-greedy.pt") != lock["checkpoint"]
        ):
            raise ValueError(
                "Release package differs from the recorded workstation run"
            )
        for source in sorted(dest.rglob("*.py")):
            name = source.relative_to(dest).as_posix()
            original = subprocess.check_output(
                ["git", "show", lock["code_revision"] + ":" + name]
            )
            if original.replace(b"\r\n", b"\n") != source.read_bytes().replace(
                b"\r\n", b"\n"
            ):
                raise ValueError("Bundled runtime differs from frozen source: " + name)
            modules[name] = sha(source)
        for corpus, manifest, source, windows in (
            (
                "confirmation",
                HERE.parent / "continuous-field/confirmation.json",
                Path("runs/continuous-field/originals"),
                "conversation-continuous-turns.json",
            ),
            (
                "replication",
                HERE.parent / "receiver-views/replication.json",
                Path("runs/receiver-views/replication/originals"),
                "continuous-turns.json",
            ),
        ):
            data = read(manifest)
            window = min(c["window"] for c in data["cases"] if c["handoffs"])
            w = data["reviewed_windows"][window]
            native = source / w["path"]
            checks = {r["path"]: r["sha256"] for r in data["files"]}
            if sha(native) != checks[w["path"]]:
                raise ValueError("Native recording changed")
            with sf.SoundFile(native) as f:
                rate = f.samplerate
                first, last = (round(w[k] * rate) for k in ("start", "end"))
                f.seek(first)
                x = f.read(last - first, dtype="float32", always_2d=True)[
                    :, w["channel"]
                ]
            wave = dest / "receiver.wav"
            sf.write(wave, x, rate, subtype="FLOAT")
            recorded = read(root / windows)
            control = root / "frozen" / (corpus + "-lock.json")
            if (
                recorded["summary"]["lock"] != sha(control)
                or read(control)["checkpoint"] != lock["checkpoint"]
            ):
                raise ValueError(
                    "Whole-window emissions belong to a different receiver"
                )
            expected = "".join(
                e["text"] for e in recorded["windows"]["unpaced"][window]["emissions"]
            ).strip()
            launch = "import os,runpy,sys;sys.path.insert(0,os.getcwd());runpy.run_module('neural_decoder.greedy_receiver',run_name='__main__')"
            actual = subprocess.check_output(
                [
                    str(args.python.resolve()),
                    "-I",
                    "-c",
                    launch,
                    "cwformer-field-greedy.pt",
                    "--wav",
                    wave.name,
                ],
                cwd=dest,
                text=True,
            ).strip()
            if expected != actual:
                raise ValueError(
                    f"Isolated package changed real receiver copy in {window}"
                )
            cases.append(
                dict(
                    corpus=corpus,
                    window=window,
                    source=w["source"],
                    rate=rate,
                    frames=len(x),
                    receiver_wav_sha256=sha(wave),
                    display_characters=len(actual),
                    text=actual,
                )
            )
    args.out.write_bytes(
        (
            json.dumps(
                dict(
                    bundle=sha(bundle),
                    checkpoint=lock["checkpoint"],
                    code_revision=lock["code_revision"],
                    runtime_modules=modules,
                    windows=cases,
                ),
                indent=2,
            )
            + "\n"
        ).encode()
    )
    print([(r["window"], r["frames"], r["display_characters"]) for r in cases])


if __name__ == "__main__":
    main()
