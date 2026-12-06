"""Fetch the original receiver recordings and reconstruct both readers' input."""

import argparse
import json
import wave
from hashlib import sha256
from math import gcd
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/strict-field"))
    args = parser.parse_args()
    sources = args.out / "sources"
    blind = args.out / "blind"
    for folder in (sources, blind):
        folder.mkdir(parents=True, exist_ok=True)
    for item in json.loads(Path(__file__).with_name("sources.json").read_bytes()):
        path = sources / (item["id"] + ".mp3")
        if not path.exists():
            with urlopen(
                Request(item["url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=90
            ) as response:
                data = response.read()
            if sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Archive changed: {item['url']}")
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Source digest mismatch: {path}")
        audio, rate = sf.read(path, always_2d=True, dtype="float64")
        divisor = gcd(rate, 8000)
        review = resample_poly(audio[:, 0], 8000 // divisor, rate // divisor)
        raw = np.clip(np.rint(review * 32768), -32768, 32767).astype("<i2").tobytes()
        if sha256(raw).hexdigest()[:12] != item["blind_id"] or len(review) != item["review_frames"]:
            raise ValueError(f"Review render mismatch for {path}; check libsndfile and scipy versions")
        with wave.open(str(blind / (item["blind_id"] + ".wav")), "wb") as output:
            output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            output.writeframes(raw)
        print(item["id"], len(audio), rate, sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
