"""Negative checks for the independent test lock and late spot exclusions."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neural_decoder import field5_data as cfg

FILE = Path(__file__).resolve().parents[1] / "benchmarks/field5/verify_selection.py"
spec = importlib.util.spec_from_file_location("verify_selection", FILE)
lock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lock)


def make_trial(label):
    return dict(
        args=dict(arm=label, steps=4500, seed=586132, lr=9e-6, parent_sha256="01"),
        steps={str(n): {} for n in [1500, 3000, 4500]},
    )


def test_registered_plan():
    names = ["base", "measured", "real", "combined", "inventory"]
    runs = {n: make_trial(n) for n in names}
    lock.check_plan(runs)
    for label in names:
        changed = copy.deepcopy(runs)
        changed[label]["steps"].pop("3000")
        with pytest.raises(ValueError, match="trajectory"):
            lock.check_plan(changed)
    runs["real"]["args"]["parent_sha256"] = "02"
    with pytest.raises(ValueError, match="schedule"):
        lock.check_plan(runs)


def test_startup_and_selection_are_linked():
    rows = [
        dict(
            objective=i / 10,
            params=7,
            step=9,
            incumbent=False,
            development={
                t: dict(cer=0.05, characters=100, clips=5) for t in ["natural", "stress"]
            },
        )
        for i in (2, 1)
    ]
    report = dict(catalog=lock.ORIGINAL, challenge="stress-sha", selected=160, options=[])
    for ms, e in ((0, 10), (160, 9)):
        report["options"].append(
            dict(
                startup_silence_ms=ms,
                objective=0.7 * (e / 100) + 0.3 * (e / 100),
                scores={
                    t: dict(characters=100, edits=e, clips=5, cer=e / 100)
                    for t in ["natural", "stress"]
                },
            )
        )
    study = dict(
        inputs={"stress": "stress-sha"},
        candidates=rows,
        neural=dict(rows[1], startup_silence_ms=160),
        startup_development=report,
    )
    assert lock.check_winner(study) == rows[1]
    study["neural"] = dict(rows[0], startup_silence_ms=160)
    with pytest.raises(ValueError, match="selection"):
        lock.check_winner(study)
    report["selected"] = 0
    with pytest.raises(ValueError, match="startup"):
        lock.check_winner(study)


def test_deployment_preserves_every_weight(tmp_path):
    original = tmp_path / "ema.pt"
    final = tmp_path / "final.pt"
    details = dict(profile="receiver", step=10, catalog_sha256=lock.ORIGINAL)
    weights = {"x": torch.tensor([1.0, 2.0])}
    torch.save(dict(details, config={}, model_state_dict=weights), original)
    meta = dict(
        details,
        config=dict(inference_chunk_ms=120),
        model_state_dict=weights,
        source_sha256=lock.sha256(original),
        decoder_defaults=dict(beam=1, startup_silence_ms=160),
    )
    torch.save(meta, final)
    winner = dict(path=str(original), sha256=meta["source_sha256"])
    lock.check_deployment(winner, final, 160)
    weights["x"][1] = 0
    torch.save(meta, final)
    with pytest.raises(ValueError, match="network"):
        lock.check_deployment(winner, final, 160)
    torch.save(dict(meta, prior_state={}), final)
    with pytest.raises(ValueError, match="content"):
        lock.check_deployment(winner, final, 160)


def test_complete_schedule_must_have_matching_exposures():
    recipe = dict(
        steps=2,
        arm="inventory",
        surveys=["s"],
        extra_sources=dict(a=3),
        survey_batches=1,
        cycles=1,
        inventory_expected=dict(original_count=2),
        inventory_batches=dict(survey=1, original=1),
    )
    data = dict(
        training_usage=dict(updates=2, original_count=2, survey=1, original=1),
        survey_usage=dict(a=3),
        coverage=dict(full_cycles=1, current_batches=0, batches_per_cycle=1),
    )
    lock.check_progress(recipe, 2, data)
    data["training_usage"]["original_count"] = 1
    with pytest.raises(ValueError, match="Incomplete"):
        lock.check_progress(recipe, 2, data)
    data["survey_usage"]["a"] = 2
    with pytest.raises(ValueError, match="survey exposure"):
        lock.check_progress(recipe, 2, data)


def test_blind_withhold(monkeypatch, tmp_path):
    rows = [
        (SimpleNamespace(id=i, sha=i, text="K", frames=8000, capture="s", split="train"), {})
        for i in ["a", "b", "c"]
    ]
    monkeypatch.setattr(cfg, "sources", lambda: {})
    monkeypatch.setattr(cfg, "Previous", lambda r: SimpleNamespace(overlap=lambda c, ch: False))
    monkeypatch.setattr(cfg, "records", lambda a, b: iter(rows))
    monkeypatch.setattr(cfg, "is_difficult", lambda c: False)
    (tmp_path / "lock.json").write_text("{}")
    p = tmp_path / "withhold.json"
    clip = dict(id="b", pcm_sha256="b", text="K")
    p.write_text(json.dumps(dict(clips=[clip])))
    original = cfg.SurveyAudio([tmp_path], 42)
    after = cfg.SurveyAudio([tmp_path], 42, withhold=p)
    assert original.identity != after.identity
    assert [c.id for _, c, _ in after.rows] == ["a", "c"]
    assert after.dropped["spot_check"] == 1
    rows.append((SimpleNamespace(id="f", sha="x", text="EE", split="test"), {}))
    rf = dict(id="f", pcm_sha256="x", text="EE", split="test", decision="alternate-modulation")
    p.write_text(json.dumps(dict(clips=[clip, rf])))
    selected = cfg.SurveyAudio([tmp_path], 42, withhold=p)
    assert selected.identity == after.identity
    assert selected.dropped["interference"] == 1
    for wrong in [dict(rf, decision="disputed"), dict(rf, split="train")]:
        p.write_text(json.dumps(dict(clips=[clip, wrong])))
        with pytest.raises(ValueError):
            cfg.SurveyAudio([tmp_path], 42, withhold=p)
    for entries in ([clip, clip], [dict(clip, text="E")], [dict(clip, id="d")]):
        p.write_text(json.dumps(dict(clips=entries)))
        with pytest.raises(ValueError):
            cfg.SurveyAudio([tmp_path], 42, withhold=p)
