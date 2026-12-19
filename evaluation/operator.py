"""Prepare and score a small blind operator comparison using the frozen RF report."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import random
import zipfile

import soundfile as sf

from evaluation.run import aggregate, score


INSTRUCTIONS = """Copy each numbered WAV without consulting a decoder, reference or another reader.
Use one pass at normal speed. Leave errors and nonstandard spellings as heard.
Use ordinary spaces, angle brackets for prosigns and # for an uncertain symbol.
In responses.csv, enter your copy, mark uncertain passages with yes, and note any
ambiguity, interference or extra listens. Leave an unheard passage blank and flag
it uncertain. Please also record your CW experience and listening setup separately.
Return the completed CSV before looking at any reference or machine output.
"""


def prepare(report, root, dest):
    candidates = defaultdict(list)
    for row in report["samples"]:
        if len(row["reference"]) >= 4 and not row["metadata"].get("uncertain"):
            candidates[row["metadata"]["source"]].append(row)
    rng = random.Random(20261219)
    selected = [r for source in sorted(candidates) for r in rng.sample(candidates[source], 8)]
    rng.shuffle(selected)
    dest.mkdir(parents=True, exist_ok=True)
    key = {}
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["file", "copy", "uncertain", "notes"])
    with zipfile.ZipFile(dest/"operator.zip", "x", zipfile.ZIP_DEFLATED) as pack:
        for i, row in enumerate(selected, 1):
            name = f"{i:02}.wav"
            key[name] = row
            c = row["metadata"]
            with sf.SoundFile(root/c["path"]) as wav:
                a = round(c["start"]*wav.samplerate)
                b = round(c["end"]*wav.samplerate)
                wav.seek(a)
                data = wav.read(b-a, always_2d=True)[:, c.get("channel", 0)]
                audio = io.BytesIO()
                sf.write(audio, data, wav.samplerate, format="WAV", subtype=wav.subtype)
            pack.writestr(name, audio.getvalue())
            writer.writerow([name, "", "", ""])
        pack.writestr("responses.csv", buf.getvalue())
        pack.writestr("instructions.txt", INSTRUCTIONS)
    (dest/"private.json").write_text(json.dumps(key), encoding="utf8")


def compare(key, answers):
    from evaluation.analysis import token_counts
    from collections import Counter

    if len(answers) != len(key) or {a["file"] for a in answers} != set(key):
        raise ValueError("Return exactly one row per WAV")
    paired, uncertain = [], []
    for answer in answers:
        name = answer["file"]
        machine = key[name]
        copy = answer["copy"].strip()
        if not copy or "#" in copy or answer["uncertain"].strip().lower() not in ("", "no", "false", "0"):
            uncertain.append(answer)
            continue
        human = score(dict(id=name, text=machine["reference"]), copy)
        paired.append((human, machine))
    result = dict(uncertain=uncertain)
    for i, label in enumerate(("operator", "receiver")):
        rows = [r[i] for r in paired]
        counts = Counter()
        for row in rows:
            token_counts(row["reference"], row["hypothesis"], counts)
        result[label] = dict(**aggregate(rows), **counts)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", type=Path)
    mode.add_argument("--responses", type=Path)
    p.add_argument("--audio-root", type=Path, default=Path("runs/local-carriers/rf-holdout/audio"))
    args = p.parse_args()
    if args.report:
        prepare(json.loads(args.report.read_bytes()), args.audio_root, args.directory)
    else:
        key = json.loads((args.directory/"private.json").read_bytes())
        with args.responses.open(encoding="utf-8-sig", newline="") as f:
            print(json.dumps(compare(key, list(csv.DictReader(f))), indent=2))
