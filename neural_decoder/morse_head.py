"""Character posterior jointly parameterized by identity and Morse spelling."""

import torch
from torch import nn
from torch.nn import functional as F

from morse_generator import MORSE_TABLE
from neural_decoder.alphabet import EXTENDED_CODES
from neural_decoder.field_data import decode_token


class SpellingHead(nn.Module):
    """A sequence of mark decisions and a duration in marks define each symbol."""

    def __init__(self, width, count):
        super().__init__()
        table = MORSE_TABLE | EXTENDED_CODES
        codes = [table[decode_token(i).strip("<>")] for i in range(2, count)]
        max_len = max(map(len, codes))
        self.max_len = max_len
        self.predict = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 2 * max_len + 3)
        )
        self.register_buffer("lengths", torch.tensor([len(c) - 1 for c in codes]), persistent=False)
        for char, name in [(".", "dit"), ("-", "dah")]:
            values = [[float(i < len(c) and c[i] == char) for c in codes] for i in range(max_len)]
            self.register_buffer(name, torch.tensor(values), persistent=False)
        # Identical waveforms share the spelling likelihood mass; the direct head
        # can still represent a context-dependent display choice for an alias.
        self.register_buffer(
            "alias_prior", torch.tensor([codes.count(c) for c in codes]).float().log(), persistent=False
        )

    def forward(self, hidden):
        values = self.predict(hidden).float()
        timing, bits, length = torch.split(values, (3, self.max_len, self.max_len), -1)
        timing = timing.log_softmax(-1)
        lengths = length.log_softmax(-1).index_select(-1, self.lengths)
        spelling = lengths + F.logsigmoid(bits) @ self.dah + F.logsigmoid(-bits) @ self.dit - self.alias_prior
        symbols = spelling.log_softmax(-1) + timing[..., 2:]
        return torch.cat((timing[..., :2], symbols), -1)


class MorseHead(nn.Linear):
    def __init__(self, width, count):
        super().__init__(width, count)
        self.spelling = SpellingHead(width, count)
        self.mix = nn.Linear(width, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.constant_(self.mix.bias, -2.5)

    def forward(self, hidden):
        direct = super().forward(hidden).float().log_softmax(-1)
        spelled = self.spelling(hidden)
        gate = self.mix(hidden).float()
        return torch.logaddexp(direct + F.logsigmoid(-gate), spelled + F.logsigmoid(gate))
