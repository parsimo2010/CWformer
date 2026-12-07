import numpy as np
import pytest
import torch

from neural_decoder.dual_frontend import DualFrontend, ReceiverBandAttention
from neural_decoder.field_data import mel_config
from neural_decoder.rf_pairs import audible, filtered
from neural_decoder.session_training import copy, training_survey
from neural_decoder.source_marks import unique_source_marks


def test_phase_evidence_preserves_original_spectra_and_measures_signed_detuning():
    from neural_decoder.phase_evidence import PhaseCorrection

    rate = 8000
    front = DualFrontend(mel_config("phase"))
    old = DualFrontend(mel_config("receiver"))
    t = torch.arange(24000, dtype=torch.float64) / rate
    for offset in (-7.0, 0.0, 7.0):
        wav = torch.cos(2 * torch.pi * (1625.0 + offset) * t).float()[None]
        extended = front(wav)[0]
        expected = old(wav)[0]
        torch.testing.assert_close(PhaseCorrection()(extended), expected)
        # 1625 Hz in the second receiver corresponds to bin 104 minus the band's start of 74.
        powers = extended[0, 40:-40, 792:].reshape(-1, 3, 112, 4)[:, 1, 30]
        imag = torch.tanh((powers[:, 2] - powers[:, 3]) * 0.5).mean()
        assert abs(float(imag) - np.sin(2 * np.pi * offset * 0.024)) < 0.01
        state, pieces = None, []
        for chunk in torch.nn.functional.pad(wav, (0, 256)).split(941, dim=-1):
            part, state = front.compute_streaming(chunk, state)
            pieces.append(part)
        torch.testing.assert_close(torch.cat(pieces, 1), extended)


def test_simultaneous_receiver_copies_keep_the_centered_original_and_other_characters():
    windows = {
        k: {"source": "rf", "start_frame": 48000, "native_offset_hz": f}
        for k, f in [("center", 0), ("offset", 490)]
    }

    def mark(symbol, pitch, t):
        return {
            "symbol": symbol,
            "code": {"E": ".", "T": "-"}[symbol],
            "pitch": pitch,
            "start": t,
            "end": t + 0.06,
        }

    cases = [
        {
            "id": "far",
            "window": "offset",
            "text": "E T",
            "characters": [mark("E", 210, 2), mark("T", 210, 3)],
            "start": 1.9,
            "end": 3.2,
            "handoffs": [],
        },
        {
            "id": "near",
            "window": "center",
            "text": "E",
            "characters": [mark("E", 700, 2.006)],
            "start": 1.9,
            "end": 2.2,
            "handoffs": [],
        },
    ]
    result, duplicate = unique_source_marks(cases, windows, 48000)
    assert [(r["text"], r["window"]) for r in result] == [
        ("T", "offset"),
        ("E", "center"),
    ]
    assert duplicate[0]["retained_case"] == "near" and result[0]["start"] > 2.06


def test_reviewed_word_boundary_split_preserves_prosign_and_source_span():
    from neural_decoder.reviewed_training import split_review

    keys = [
        {"symbol": k, "start": i * 1.0, "end": i + 0.2, "pitch": 700}
        for i, k in enumerate(["<BT>", "A", "B", "C", "D", "E", "F", "G", "H", "I"])
    ]
    row = {"characters": keys, "text": "<BT>ABC DEF GHI", "start": 0.0, "end": 9.4}
    parts = list(split_review(row))
    assert " ".join(p["text"] for p in parts) == row["text"]
    assert parts[0]["start"] == 0 and parts[-1]["stop"] == round(9.4 * 8000)
    assert parts[0]["stop"] == parts[1]["start"]


def test_session_adaptation_rejects_validation_and_overlapping_parent(tmp_path):
    import json

    survey = {
        "sample_rate": 48000,
        "original_frames": 48000 * 400,
        "source": "one",
        "split": "valid",
        "source_bounds": [0, 48000 * 240],
        "channels": {},
    }
    path = tmp_path / "survey.json"
    path.write_text(json.dumps(survey))
    with pytest.raises(ValueError, match="training audio"):
        training_survey(tmp_path)
    survey["split"] = "train"
    survey["channels"]["render"] = {
        "source": "one",
        "start_frame": 100,
        "end_frame": 48000 * 241,
    }
    path.write_text(json.dumps(survey))
    with pytest.raises(ValueError, match="training boundary"):
        training_survey(tmp_path)


def test_pseudo_label_confidence_uses_peaks_after_ctc_collapse():
    scores = np.full((5, 65), -20.0)
    scores[np.arange(5), [2, 2, 0, 2, 1]] = [-0.2, -0.05, -0.01, -0.12, -0.07]
    text, peaks = copy(scores)
    assert len(text) == 2 and text[0] == text[1]
    np.testing.assert_allclose(peaks, [-0.05, -0.12])


def test_upper_band_translation_reuses_the_original_feature_grid():
    rate = 8000
    t = torch.arange(rate * 2, dtype=torch.float64) / rate
    env = 0.8 + 0.12 * torch.cos(2 * torch.pi * 8 * t)
    front = DualFrontend(mel_config("receiver"))
    base = front((env * torch.cos(2 * torch.pi * 687.5 * t)).float()[None])[0]
    for bands in (1, 2):
        freq = 687.5 + 1000 * bands
        high = front((env * torch.cos(2 * torch.pi * freq * t)).float()[None])[0]
        original = base[:, 5:-5, 40:152]
        shifted = high[:, 5:-5, 264 * bands + 40 : 264 * bands + 152]
        # The shared long-aperture peak tracks the same carrier bin and level.
        torch.testing.assert_close(shifted.argmax(-1), original.argmax(-1))
        torch.testing.assert_close(
            shifted.amax(-1), original.amax(-1), atol=1e-4, rtol=1e-5
        )


def test_receiver_band_attention_has_identical_history_at_arbitrary_block_edges():
    torch.manual_seed(63)
    band = ReceiverBandAttention().eval()
    torch.nn.init.normal_(band.correction[-1].weight)
    features = torch.randn(2, 85, 792)
    with torch.inference_mode():
        whole, _ = band(features)
        history, parts = None, []
        for block in features.split(7, 1):
            y, history = band(block, history)
            parts.append(y)
        torch.testing.assert_close(whole, torch.cat(parts, 1), atol=1e-5, rtol=1e-5)


def test_receiver_tuning_preserves_a_mark_and_its_original_length():
    envelope = np.zeros(2017, np.complex64)
    envelope[750:1050] = 1
    narrow = filtered(envelope, 160, -14)
    for freq in (625, 1625, 2625):
        signal = audible(narrow, freq, 8066)
        assert len(signal) == 8066
        # Every 8 ms window covers an integral number of cycles at these pitches.
        power = np.convolve(signal**2, np.ones(64) / 64, "same")
        left, right = np.flatnonzero(power > 0.17)[[0, -1]]
        assert abs(left - 3000) < 24
        assert abs(right - 4200) < 24
