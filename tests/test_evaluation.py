import json
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
from evaluation.run import aggregate, evaluate, load_manifest, score


def test_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    item = dict(id="a", path="sample.wav", text="CQ")
    path.write_text(json.dumps(dict(cases=[item, item])))
    with pytest.raises(ValueError, match="unique"):
        load_manifest(path)


def test_scoring():
    correct = score(dict(id="a", text="cq  DE +"), "CQ DE <AR>")
    noisy = score(dict(id="b", text="A B"), "AB")
    unknown = score(dict(id="c", text="", uncertain=True), "CQ")
    assert correct["cer"] == 0
    assert noisy["cer"] == 1/3 and noisy["wer"] == 1
    assert unknown["wer"] is None
    result = aggregate([correct, noisy, unknown])
    assert result["scored"] == 2 and result["cer"] == 1/13 and result["wer"] == 2/5


def test_end_to_end(tmp_path):
    manifest = tmp_path / "manifest.json"
    case = dict(id="test", path="sample.wav", text="CQ CQ DE W1AW K", wpm=20)
    manifest.write_text(json.dumps(dict(cases=[case])))
    output = tmp_path / "report.json"
    summary = evaluate(manifest, Path("web/int8.onnx"), Path("web"), output)
    report = json.loads(output.read_bytes())
    assert report["samples"][0]["metadata"]["wpm"] == 20
    assert report["samples"][0]["hypothesis"] == case["text"]
    assert summary["cer"] == summary["wer"] == 0
