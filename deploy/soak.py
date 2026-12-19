"""Paced single-stream check using the bundled 20 WPM test transmission."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
import onnxruntime
import psutil
import soundfile as sf

from deploy.field5 import Model, Stream


def measure(path, threads, seconds):
    audio, rate = sf.read("web/sample.wav", dtype="float32")
    if rate != 8000 or len(audio) != 78240:
        raise ValueError("Use the bundled 20 WPM transmission")
    # The generated waveform has a 60 ms dot. A gap of at least two dots
    # separates letters. Measure the trailing edge before any resampling.
    active = np.flatnonzero(np.abs(audio) > .005)
    ends = np.r_[active[:-1][np.diff(active) > 960], active[-1]] / rate
    expected = "CQCQDEW1AWK"
    assert len(ends) == len(expected)
    count = int(np.ceil(seconds * rate / len(audio)))
    model = Model(path, threads)
    stream = Stream(model, rate)
    process = psutil.Process()
    work, late, memory, emissions = [], [], [], []
    frames = 0
    cpu = time.process_time()
    start = time.perf_counter()
    for _ in range(count):
        for i in range(0, len(audio), 960):
            block = audio[i:i+960]
            frames += len(block)
            deadline = start + frames / rate
            wait = deadline - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            before = time.perf_counter()
            text = stream.feed(block)
            done = time.perf_counter()
            work.append(done-before)
            late.append(done-deadline)
            emissions.extend((char, done-start) for char in text if char != " ")
        memory.append(process.memory_info().rss)
    before = time.perf_counter()
    tail = stream.feed([], final=True)
    work.append(time.perf_counter()-before)
    elapsed = time.perf_counter()-start
    cpu = time.process_time()-cpu
    # Only assign delays when all non-space characters align exactly. Report
    # unmatched/EOF copy explicitly instead of silently measuring a subset.
    copy = "".join(char for char, _ in emissions) + tail.replace(" ", "")
    exact = copy == expected*count
    delays = []
    if exact:
        delays = [t - (i//len(ends)*len(audio)/rate + ends[i%len(ends)])
                  for i, (_, t) in enumerate(emissions)]

    def ms(values):
        return round(1000*np.percentile(values, 95), 2) if len(values) else None

    return dict(system=platform.platform(), python=platform.python_version(),
                onnxruntime=onnxruntime.__version__, threads=threads, model=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                audio_s=frames/rate, wall_s=elapsed, cpu_percent_one_core=cpu*100/elapsed,
                rss_first_mib=memory[0]/2**20, rss_last_mib=memory[-1]/2**20,
                rss_peak_sampled_mib=max(memory)/2**20, rtf=sum(work)/(frames/rate),
                block_p95_ms=ms(work[:-1]), missed_120ms=sum(x > .12 for x in late),
                first_500_delivery_p95_ms=ms(late[:500]), last_500_delivery_p95_ms=ms(late[-500:]),
                exact_non_space=exact, expected_keys=len(expected)*count, in_stream_keys=len(emissions),
                eof_text=tail, mark_to_correct_key_p95_ms=ms(delays))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if min(a.seconds, a.threads) < 1:
        p.error("Duration and thread count must be positive")
    result = json.dumps(measure(a.model, a.threads, a.seconds), indent=2)
    if a.output:
        a.output.write_text(result+"\n", encoding="utf8")
    print(result)
