"""Draw mark and gap lengths for new text from individual measured training senders."""

from collections import defaultdict
import re

import numpy as np

from morse_generator import MORSE_TABLE
from neural_decoder.alphabet import EXTENDED_CODES


CODES = MORSE_TABLE | EXTENDED_CODES


class SenderTimings:
    def __init__(self, clips, annotations):
        by_capture = defaultdict(list)
        for clip in clips:
            if clip.split != "train" or clip.id not in annotations or not clip.wpm:
                continue
            row = annotations[clip.id]
            if row["sha"] != clip.sha:
                raise ValueError("Timing donor PCM changed")
            unit_ms = 1200 / clip.wpm
            edges = row["edges_ms"]
            offset = 0
            gaps = []
            style = defaultdict(list)
            for symbol in re.findall(r"<[^>]+>|.", clip.text.upper()):
                if symbol == " ":
                    if gaps:
                        gaps[-1] = "word"
                    continue
                code = CODES.get(symbol.strip("<>"))
                if not code or offset + len(code) > len(edges):
                    break
                for mark in code:
                    a, b = edges[offset]
                    style[mark].append((b - a) / unit_ms)
                    if offset:
                        style[gaps[-1]].append((a - edges[offset-1][1]) / unit_ms)
                    offset += 1
                    gaps.append("element")
                gaps[-1] = "letter"
            else:
                if offset == len(edges) and len(style["letter"]) >= 2 and style["word"]:
                    # Incomplete, ambiguous and crop-edge marks cannot supply reliable sender timing.
                    if all(values and min(values) > 0 for values in style.values()):
                        by_capture[clip.capture].append(dict(style))
        self.by_capture = list(by_capture.values())
        if not self.by_capture:
            raise ValueError("No eligible training sender timings")

    def draw(self, rng):
        group = self.by_capture[rng.integers(len(self.by_capture))]
        return group[rng.integers(len(group))]


def empirical_elements(text, unit, style, rng):
    """Cycle through each donor's measurements from independently drawn starting positions."""
    defaults = {".": 1., "-": 3., "element": 1., "letter": 3., "word": 7.}
    positions = {kind: int(rng.integers(len(values))) for kind, values in style.items()}

    def duration(kind):
        values = style.get(kind)
        if not values:
            return defaults[kind] * unit
        i = positions[kind]
        positions[kind] = (i + 1) % len(values)
        return float(np.clip(values[i], .15, 30)) * unit

    elements = []
    for word_index, word in enumerate(text.split()):
        if word_index:
            elements.append((False, duration("word")))
        letters = [word] if len(word) > 1 and word in CODES else list(word)
        for letter_index, symbol in enumerate(letters):
            if letter_index:
                elements.append((False, duration("letter")))
            for i, mark in enumerate(CODES[symbol]):
                if i:
                    elements.append((False, duration("element")))
                elements.append((True, duration(mark)))
    return elements
