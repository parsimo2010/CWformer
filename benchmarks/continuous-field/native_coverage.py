"""One-to-one time-and-symbol coverage on uninterrupted native audio with unscored gaps."""

import re

import numpy as np


def timely_matches(keys, emissions):
    # Prefer maximum coverage, then minimum total positive latency. A commit
    # can satisfy at most one reference, including repeated characters.
    n, m = len(keys), len(emissions)
    scores = np.zeros((n + 1, m + 1), dtype=np.int64)
    moves = np.zeros((n + 1, m + 1), dtype=np.uint8)
    reward = (min(n, m) + 1) * 800001
    for i, k in enumerate(keys, 1):
        for j, (symbol, time) in enumerate(emissions, 1):
            best = scores[i - 1, j]
            move = 1
            if scores[i, j - 1] > best:
                best = scores[i, j - 1]
                move = 2
            lag = round(1e6 * (time - k["end"]))
            if symbol == k["symbol"] and 0 <= lag < 800000:
                hit = scores[i - 1, j - 1] + reward - lag
                if hit > best:
                    best, move = hit, 3
            scores[i, j] = best
            moves[i, j] = move
    i, j = n, m
    matches = {}
    while i and j:
        move = moves[i, j]
        if move == 3:
            matches[i - 1] = j - 1
        if move != 2:
            i -= 1
        if move != 1:
            j -= 1
    return matches


def continuous_coverage(manifest, recording):
    rows = []
    false_alarms = 0
    quiet_seconds = 0.0
    for win, window in manifest["reviewed_windows"].items():
        cases = [r for r in manifest["cases"] if r["window"] == win]
        keys = sorted(
            (
                dict(k, case=r["id"], index=i)
                for r in cases
                for i, k in enumerate(r["characters"])
            ),
            key=lambda k: k["start"],
        )
        emissions = [
            (symbol, window["start"] + e["wall_s"])
            for e in recording["windows"]["paced"][win]["emissions"]
            if not e["eof"]
            for symbol in re.findall(
                r"<[A-Z]+>|[^ ]", e["text"].replace("=", "<BT>").replace("+", "<AR>")
            )
        ]
        matches = timely_matches(keys, emissions)
        for i, k in enumerate(keys):
            t = emissions[matches[i]][1] if i in matches else None
            rows.append(
                dict(
                    window=win,
                    case=k["case"],
                    index=k["index"],
                    symbol=k["symbol"],
                    end=k["end"],
                    wall_s_from_source_start=t,
                    lag_ms=None if t is None else 1000 * (t - k["end"]),
                )
            )
        for r in cases:
            if not r["characters"] and r["end"] > r["start"] + 0.8:
                quiet_seconds += r["end"] - r["start"] - 0.8
                false_alarms += sum(
                    r["start"] + 0.8 <= t < r["end"] for _, t in emissions
                )
    return dict(
        verified_keys=len(rows),
        matched_within_800ms=sum(r["lag_ms"] is not None for r in rows),
        quiet_seconds_after_800ms=quiet_seconds,
        false_commits_in_reviewed_quiet=false_alarms,
        keys=rows,
    )
