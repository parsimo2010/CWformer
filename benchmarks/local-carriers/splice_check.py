"""Exercise novel real-character transmissions before acoustic optimization."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_data import catalog, encode_reference
from neural_decoder.hybrid_audio import HybridAudio
from neural_decoder.keyed_splices import KeyedSplices
from neural_decoder.sender_timing import CODES


def main():
    source = Path("data/morsedecode-cw/corpus.json")
    clips, meta = catalog(source)
    marks = json.loads(Path("runs/v3-marks.json").read_bytes())
    if marks["catalog"] != meta["sha256"]:
        raise ValueError("Wrong source catalog")
    baseline = HybridAudio(source.parent, clips, Path("recordings"), extended=True)
    gen = KeyedSplices(source.parent, clips, marks["rows"], baseline.noise)
    counts, sessions = Counter(), Counter()
    donors, snr, qrm = set(), [], []
    for s in range(512):
        wave, target, info = gen.waveform(s)
        assert (
            wave.shape == (53520,) and np.isfinite(wave).all() and np.max(abs(wave)) < 1
        )
        chars = info["keys"]
        ids = [encode_reference(k["symbol"], extended=True)[1] for k in chars]
        assert ids == [i for i in encode_reference(target, extended=True) if i != 1]
        edges = [t for k in chars for edge in k["marks"] for t in edge]
        assert 0 <= edges[0] < edges[-1] <= len(wave) and np.all(np.diff(edges) > 0)
        for k in chars:
            assert len(k["marks"]) == len(CODES[k["symbol"].strip("<>")])
            assert (
                gen.clips[k["donor"]].split == "train"
                and gen.clips[k["donor"]].capture == k["source"]
            )
            donors.add(k["donor"])
            sessions[k["source"]] += 1
        counts.update(
            waves=1,
            keyed=len(chars),
            waveform_samples=len(wave),
            display=len(target),
            actual_two_senders=int(len({k["source"] for k in chars}) > 1),
            with_competing_station=int(info["qrm"] is not None),
        )
        snr.append(float(info["snr"]))
        if info["qrm"] is not None:
            qrm.append(float(info["qrm"]))
        if s < 10:
            x, t, details = gen.waveform(s)
            assert np.array_equal(x, wave) and t == target and details == info
    report = dict(
        catalog=meta["sha256"],
        counts=counts,
        actual_clips=len(donors),
        available_sources=len(gen.groups),
        actual_by_source=sessions,
        nominal_snr_db_range=[min(snr), max(snr)],
        active_qrm_db_range=[min(qrm), max(qrm)],
    )
    (HERE / "splice-audit.json").write_bytes(
        (json.dumps(report, indent=2) + "\n").encode()
    )
    print(counts, len(donors), len(sessions))


if __name__ == "__main__":
    main()
