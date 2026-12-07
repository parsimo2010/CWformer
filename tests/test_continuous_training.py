import itertools
import math

import numpy as np
import soundfile as sf
import torch

from neural_decoder.continuous_training import Interval, acoustic_example, partial_ctc


def test_partial_ctc_marginalizes_edge_spaces_and_ignores_unknown_frames():
    output = torch.tensor(
        [
            [0.64, 0.15, 0.21],
            [0.15, 0.67, 0.18],
            [0.1, 0.21, 0.69],
            [0.3, 0.18, 0.52],
            [0.6, 0.25, 0.15],
            [0.4, 0.2, 0.4],
        ],
        requires_grad=True,
    )
    target = (2,)
    selected = output[1:5].detach().numpy()
    probability = 0.0
    for path in itertools.product(range(3), repeat=len(selected)):
        observed = tuple(k for k, _ in itertools.groupby(path) if k)
        if observed in (target, (1, 2), (2, 1), (1, 2, 1)):
            probability += math.prod(
                float(row[key]) for row, key in zip(selected, path)
            )
    value = partial_ctc(output.log().unsqueeze(1), [(None, target, (1, 5), [])])
    assert abs(value.item() + math.log(probability)) < 1e-6
    value.backward()
    assert torch.equal(output.grad[[0, 5]], torch.zeros(2, 3))
    assert torch.isfinite(output.grad).all()


def test_acoustic_context_keeps_native_mark_grid_and_never_crops_supervised_text(
    tmp_path,
):
    wave = np.linspace(-0.99, 0.99, 16000, dtype="float32")
    path = tmp_path / "capture.wav"
    sf.write(path, wave, 8000, subtype="FLOAT")
    part = Interval(path, "test", 8500, 15997, (2,), ((15745, 2),))

    def front(audio, rate, field):
        assert rate == 8000 and not field
        return audio[::80, None]

    empty = acoustic_example(part, front, 0)
    context = acoustic_example(part, front, 4800)
    for sample in (empty, context):
        assert sample[1] == (2,)
        assert 0 <= sample[2][0] < sample[2][1] <= (len(sample[0]) + 1) // 2
        assert sample[2][0] <= sample[3][0][0] + 9 < sample[2][1]
    distance = context[2][0] - empty[2][0]
    assert distance == 30
    np.testing.assert_array_equal(context[0][2 * distance :], empty[0])
