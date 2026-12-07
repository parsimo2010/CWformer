"""Acquire a date-isolated sample from the owner's public off-air conversation archive."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import shutil
import subprocess
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
PUBLISHER = "1XaF3Mvwa6WvgOCzZjp0NwzgnYdNHsW2Q"
YEARS = {
    2017: ("confirmation", 2),
    2018: ("confirmation", 2),
    2019: ("confirmation", 2),
    2020: ("train", 4),
    2021: ("train", 4),
    2022: ("train", 4),
    2023: ("train", 4),
    2024: ("development", 1),
    2025: ("development", 1),
}
FREQUENCY = re.compile(
    r"(?<!\d)(?:7[0-3]\d{2}|14[0-3]\d{2})(?!\d)|(?<!\d)(?:7[.,][0-3]\d{2}|14[.,][0-3]\d{2})\s*mhz",
    re.I,
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode())


class PublicRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.rows = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if fields.get("role") == "row":
            self.current = fields.get("data-id")
        name = fields.get("data-tooltip")
        if self.current and name:
            self.rows.setdefault(self.current, name)


def rows(root, file_id):
    path = root / "index" / (file_id + ".html")
    if not path.exists():
        with urllib.request.urlopen(
            "https://drive.google.com/drive/folders/" + file_id, timeout=45
        ) as res:
            content = res.read()
        path.write_bytes(content)
    parsed = PublicRows()
    parsed.feed(path.read_text(encoding="utf8"))
    return sorted(
        ((name, key) for key, name in parsed.rows.items()),
        key=lambda item: (item[0].casefold(), item[1]),
    )


def acquire(root, event):
    file_id = event["id"]
    path = root / "originals" / (file_id + ".mp3")
    if not path.exists():
        temp = path.with_suffix(".partial")
        url = (
            "https://drive.usercontent.google.com/download?id="
            + file_id
            + "&export=download"
        )
        with urllib.request.urlopen(url, timeout=90) as res, temp.open("wb") as out:
            if res.status != 200:
                raise ValueError(
                    f"Incomplete native file response for {file_id}: {res.status}"
                )
            shutil.copyfileobj(res, out)
        temp.replace(path)
    digest = sha(path)
    if "sha256" in event and digest != event["sha256"]:
        raise ValueError(f"Published native recording changed for {event['date']}")
    playback = path
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        # One catalogued MP3 is an MP4/AAC container. Keep the original bytes
        # and produce a same-rate, same-channel floating PCM for random seeking.
        import imageio_ffmpeg

        with path.open("rb") as stream:
            if stream.read(8)[4:] != b"ftyp":
                raise
        playback = path.with_suffix(".wav")
        if not playback.exists():
            tmp = playback.with_suffix(".partial.wav")
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_f32le",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(playback)
        info = sf.info(playback)
    playable_hash = sha(playback) if playback != path else digest
    if "playback_sha256" in event and event["playback_sha256"] != playable_hash:
        raise ValueError(f"Playable native audio changed for {event['date']}")
    return dict(
        event,
        sha256=digest,
        channels=info.channels,
        rate=info.samplerate,
        frames=info.frames,
        downloaded_path=path.name,
        path=playback.name,
        playback_sha256=playable_hash,
    )


def discover(root, year, year_id):
    partition, count = YEARS[year]
    chosen, examined = [], []
    for folder, folder_id in rows(root, year_id):
        date = re.match(r"^(\d{8})(?:\D|$)", folder)
        if (
            not date
            or not date[1].startswith(str(year))
            or any(e["date"] == date[1] for e in chosen)
        ):
            continue
        eligible = [
            (name, key)
            for name, key in rows(root, folder_id)
            if name.lower().endswith(".mp3 audio") and FREQUENCY.search(name)
        ]
        examined.append(dict(folder=folder, folder_id=folder_id, eligible=eligible))
        if eligible:
            name, file_id = eligible[0]
            event = dict(
                id=file_id,
                date=date[1],
                folder_id=folder_id,
                filename=name.removesuffix(" Audio"),
                split=partition,
            )
            chosen.append(acquire(root, event))
        if len(chosen) == count:
            break
    write(root / "index" / f"{year}-survey.json", examined)
    print(year, len(chosen), "of", count, "date-isolated originals", flush=True)
    return chosen


def intervals(event):
    rate, end = event["rate"], event["frames"]
    if event["split"] == "train":
        if end <= 480 * rate:
            selected = [(0, end)]
        else:
            selected = [
                (
                    round((i + 0.5) * end / 8 - 22.5 * rate),
                    round((i + 0.5) * end / 8 + 22.5 * rate),
                )
                for i in range(8)
            ]
        for first, stop in selected:
            edges = np.linspace(
                first, stop, math.ceil((stop - first) / (45 * rate)) + 1, dtype=int
            )
            yield from ((int(lo), int(hi)) for lo, hi in zip(edges, edges[1:]))
    elif end <= 180 * rate:
        yield 0, end
    else:
        for center in (end / 4, 3 * end / 4):
            yield round(center - 45 * rate), round(center + 45 * rate)


def render(root, events):
    maps = {event["split"]: {} for event in events}
    for event in events:
        split = event["split"]
        wavs = root / split / "blind"
        wavs.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(root / "originals" / event["path"]) as f:
            for first, stop in intervals(event):
                f.seek(first)
                audio = f.read(stop - first, dtype="float32", always_2d=True)[:, 0]
                div = math.gcd(8000, f.samplerate)
                signal = resample_poly(audio, 8000 // div, f.samplerate // div)
                name = hashlib.sha256(
                    f"conversation|{event['sha256']}|{first}".encode()
                ).hexdigest()[:12]
                path = wavs / (name + ".wav")
                sf.write(path, np.clip(signal, -1, 1), 8000, subtype="PCM_16")
                maps[split][name] = dict(
                    source=event["id"],
                    path=event["path"],
                    channel=0,
                    start=first / f.samplerate,
                    end=stop / f.samplerate,
                    sha256=sha(path),
                )
    for split, mapping in maps.items():
        write(root / split / "map.json", mapping)
        print(
            split,
            len(mapping),
            sum(r["end"] - r["start"] for r in mapping.values()),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/continuous-field"))
    p.add_argument("--sources", type=Path, help="Reproduce from a frozen source list")
    args = p.parse_args()
    for child in ("index", "originals"):
        (args.out / child).mkdir(exist_ok=True, parents=True)
    if args.sources:
        events = [acquire(args.out, r) for r in json.loads(args.sources.read_bytes())]
    else:
        years = {
            int(n[:4]): k
            for n, k in rows(args.out, PUBLISHER)
            if re.fullmatch(r"\d{4} Shared folder", n)
        }
        with concurrent.futures.ThreadPoolExecutor(3) as workers:
            futures = [
                workers.submit(discover, args.out, year, years[year]) for year in YEARS
            ]
            events = [event for future in futures for event in future.result()]
    if len({r["sha256"] for r in events}) != len(events) or len(
        {r["date"] for r in events}
    ) != len(events):
        raise ValueError("Duplicate source recording or date")
    write(args.out / "sources.json", events)
    render(args.out, events)


if __name__ == "__main__":
    main()
