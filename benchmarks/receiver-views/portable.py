"""Build and smoke-test the standalone greedy CPU receiver outside the training checkout."""

import argparse
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neural_decoder.greedy_receiver import acoustic_model, receive_file


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_audio(path):
    dit, rate = 0.06, 44100
    pieces = [np.zeros(round(rate * 0.2))]
    for symbol in ("-", "..-"):
        for i, mark in enumerate(symbol):
            t = np.arange(round(rate * dit * (3 if mark == "-" else 1))) / rate
            envelope = np.clip(np.minimum(t, t[-1] - t) / 0.004, 0, 1)
            pieces.append(0.55 * np.sin(2 * np.pi * 700 * t) * envelope)
            pieces.append(
                np.zeros(round(rate * dit * (1 if i + 1 < len(symbol) else 3)))
            )
    pieces.append(np.zeros(round(rate * 0.7)))
    sf.write(path, np.concatenate(pieces), rate, subtype="PCM_16")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--verify-python",
        type=Path,
        help="Interpreter from a fresh installation of the pinned CPU dependencies",
    )
    args = p.parse_args()
    lock = json.loads(args.lock.read_bytes())
    weights = torch.load(args.checkpoint, map_location="meta", weights_only=True)
    defaults = weights.get("decoder_defaults", {})
    if (
        sha(args.checkpoint) != lock["checkpoint"]
        or defaults.get("beam") != 1
        or defaults.get("startup_silence_ms", 0) != lock.get("startup_silence_ms", 0)
        or any(k in weights for k in ("prior_state", "members"))
    ):
        raise ValueError("Bundle requires the exact standalone greedy acoustic package")
    model = acoustic_model(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial")
    with tempfile.TemporaryDirectory() as tmpdir:
        folder = Path(tmpdir)
        wav = folder / "smoke.wav"
        test_audio(wav)
        sink = io.StringIO()
        receive_file(model, wav, sink)
        expected = sink.getvalue().strip()
        modules = set()
        for module in list(sys.modules.values()):
            src = getattr(module, "__file__", None)
            if src:
                file = Path(src).resolve()
                if (
                    file.suffix == ".py"
                    and file.is_file()
                    and file.is_relative_to(ROOT)
                    and file.relative_to(ROOT).parts[0]
                    not in ("benchmarks", "runs", "tests")
                    and not file.relative_to(ROOT).parts[0].startswith(".")
                ):
                    modules.add(file)
        with zipfile.ZipFile(
            temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as bundle:
            for file in sorted(modules):
                bundle.write(file, file.relative_to(ROOT).as_posix())
            bundle.write(args.checkpoint, "cwformer-field-greedy.pt")
            bundle.write(args.lock, "configuration-lock.json")
            bundle.writestr(
                "requirements.txt",
                f"numpy=={np.__version__}\nscipy=={scipy.__version__}\nsoundfile=={sf.__version__}\n",
            )
            guide = f"""# CWformer standalone greedy streaming receiver

The reference configuration uses Python {platform.python_version()}, PyTorch {torch.__version__}, libsndfile {sf.__libsndfile_version__}, two CPU inference threads, one interop thread and 120 ms source chunks. The checkpoint SHA-256 is `{lock["checkpoint"]}`.

Extract the ZIP into a directory and run the following commands there with the matching Python interpreter. For live input, also install the sounddevice package. Decode the selected channel of a WAV or an MP3, or feed signed little-endian mono PCM at its native rate. Text appears as each greedy CTC character becomes permanent.

```bash
python -m pip install torch=={str(torch.__version__).split("+")[0]} --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m neural_decoder.greedy_receiver cwformer-field-greedy.pt --wav receiver.wav
python -m neural_decoder.greedy_receiver cwformer-field-greedy.pt --wav stereo.wav --channel 1
python -m neural_decoder.greedy_receiver cwformer-field-greedy.pt --stdin-rate 48000 < receiver.pcm
python -m neural_decoder.greedy_receiver cwformer-field-greedy.pt --device
```
"""
            bundle.writestr("README.md", guide)
        with zipfile.ZipFile(temp) as bundle:
            if bad := bundle.testzip():
                raise ValueError(f"Corrupt receiver package member {bad}")
            bundle.extractall(folder)
        # Isolated mode removes PYTHONPATH and the training checkout from module discovery.
        program = (
            "import os,runpy,sys; sys.path.insert(0,os.getcwd()); "
            "runpy.run_module('neural_decoder.greedy_receiver',run_name='__main__')"
        )
        interpreter = (
            str(args.verify_python.resolve()) if args.verify_python else sys.executable
        )
        installed = json.loads(
            subprocess.check_output(
                [
                    interpreter,
                    "-I",
                    "-c",
                    "import json,platform,numpy,scipy,soundfile,torch;print(json.dumps(dict("
                    "python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,"
                    "scipy=scipy.__version__,soundfile=soundfile.__version__,libsndfile=soundfile.__libsndfile_version__)))",
                ],
                cwd=folder,
                text=True,
            )
        )
        # The initial field freeze recorded libsndfile but omitted the two Python
        # wrapper versions. The package pins those from the environment that built it.
        expected_versions = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__,
        }
        if installed != expected_versions or any(
            lock.get(k, v) != v for k, v in installed.items()
        ):
            raise ValueError(
                f"Standalone environment differs from frozen runtime: {installed}"
            )
        cli = [interpreter, "-I", "-c", program, "cwformer-field-greedy.pt"]
        shipped = subprocess.check_output(
            [*cli, "--wav", "smoke.wav"], cwd=folder, text=True
        )
        if shipped.strip() != expected or expected != "TU":
            raise ValueError(
                f"Isolated receiver smoke copy {shipped!r}, expected TU, reference {expected!r}"
            )
        raw, rate = sf.read(wav, dtype="int16")
        piped = subprocess.check_output(
            [*cli, "--stdin-rate", str(rate)],
            cwd=folder,
            input=raw.astype("<i2").tobytes(),
        ).decode()
        if piped.strip() != expected:
            raise ValueError(
                f"Standalone PCM pipe returned {piped!r}, expected {expected!r}"
            )
    temp.replace(args.out)
    print(args.out, sha(args.out), len(modules), expected, flush=True)


if __name__ == "__main__":
    main()
