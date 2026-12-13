"""Validate the release guards on tiny artificial replay manifests."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "benchmarks/field5/artifacts.py"
spec = importlib.util.spec_from_file_location("saved_artifacts", script)
art = importlib.util.module_from_spec(spec)
spec.loader.exec_module(art)


def save(p, record):
    encoded = (json.dumps(record) + "\n").encode()
    p.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def test_replays_validate_both_measurements_and_output(tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"network")
    locks = tmp_path / "frozen"
    locks.mkdir()
    (tmp_path / "archival-regression").mkdir()
    for name, tag in (
        ("confirmation", "confirmation"),
        ("replication", "replication"),
        ("20m", "published_20m"),
        ("rf", "rf"),
        ("archive", "archive"),
    ):
        token = save(locks / (tag + "-lock.json"), dict(checkpoint=art.sha256(model), corpus=tag))
        dest = tmp_path / "archival-regression" if name == "archive" else tmp_path
        for mode in ["unpaced"] if name == "20m" else ["unpaced", "paced"]:
            f = dest / (name + "-" + mode + ".json")
            save(
                f,
                dict(
                    lock=token,
                    paced=mode == "paced",
                    all=dict(cases=1),
                    same_copy_as_unpaced=True,
                ),
            )
            save(f.with_suffix(".jsonl"), dict(id="a", observed="A"))
    art.verify_replays(tmp_path, model)
    bad = tmp_path / "rf-paced.jsonl"
    save(bad, dict(id="a", observed="T"))
    with pytest.raises(ValueError, match="Pacing"):
        art.verify_replays(tmp_path, model)
    bad.write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        art.verify_replays(tmp_path, model)
    model.write_bytes(b"another")
    with pytest.raises(ValueError, match="package"):
        art.verify_replays(tmp_path, model)


def test_reject_wrong_matrix_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(art, "HERE", tmp_path)
    code = save(tmp_path / "keying_matrix.py", "source")
    cases = [dict(pcm="a"), dict(pcm="b")]
    challenge = save(tmp_path / "matrix.json", dict(count=2, cases=cases))
    models = []
    for name in ("v4", "field5"):
        model = tmp_path / name
        models.append(model)
        digest = save(model, "net " + name)
        save(
            tmp_path / ("matrix-" + name + ".json"),
            dict(checkpoint=digest, script=code, challenge=challenge, predictions=cases),
        )
    files = []
    art.include_matrix(files, tmp_path, models[1], models[0])
    assert len(files) == 2
    with pytest.raises(ValueError, match="challenge"):
        art.include_matrix([], tmp_path, models[0], models[1])
    save(tmp_path / "matrix.json", dict(count=3, cases=cases))
    with pytest.raises(ValueError, match="challenge"):
        art.include_matrix([], tmp_path, models[1], models[0])
