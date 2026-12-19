import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

pytest.importorskip("onnxruntime")
from deploy.field5 import Model, Stream


def test_site_model_streams_and_resets():
    model = Model(Path("web/int8.onnx"))
    audio, rate = sf.read("web/sample.wav", dtype="float32")
    for size in (960, 1379):
        decoder = Stream(model, rate)
        output = "".join(decoder.feed(audio[i:i+size]) for i in range(0, len(audio), size))
        output += decoder.feed([], final=True)
        assert output.strip() == "CQ CQ DE W1AW K"
        assert decoder.state["k0"].shape[2] == 250
        with pytest.raises(RuntimeError):
            decoder.feed([], final=True)


def test_small_export(tmp_path):
    pytest.importorskip("onnx")
    from scripts.export_field5 import export
    from neural_decoder.conformer import ConformerConfig
    from neural_decoder.cwformer import CWFormer, CWFormerConfig
    from neural_decoder.field_data import mel_config
    from neural_decoder.listen_field import OnlineCW

    torch.manual_seed(45)
    config = ConformerConfig(d_model=32, d_ff=64, n_heads=2, n_layers=2, conv_kernel=7,
                             max_cache_len=250)
    model = CWFormer(CWFormerConfig(mel=mel_config("receiver"), conformer=config,
                     num_classes=65, spelling_head=True, causal_level=True, subsample_channels=8)).eval()
    with torch.no_grad():
        model.ctc_head.bias[0] = 2
        model.ctc_head.mix.bias.fill_(-5)
    export(copy.deepcopy(model), tmp_path)
    audio, rate = sf.read("web/sample.wav", dtype="float32")
    audio = audio[:45673]
    target = []
    ref = OnlineCW(model, seeded_crop=True, observe=target.append)
    expected = ref.feed(audio) + ref.flush()
    scores = []
    stream = Stream(Model(tmp_path / "fp32.onnx"), rate)
    observed = stream.feed(audio, final=True, observe=scores.append)
    assert observed == expected
    np.testing.assert_allclose(np.vstack(scores), np.vstack(target)[6:], atol=.002, rtol=.0001)
    assert stream.state["k0"].shape[2] == 250
    quantized = Stream(Model(tmp_path / "int8.onnx"), rate)
    quantized.feed(audio, final=True)
    assert quantized.state["pos"] == stream.state["pos"]
