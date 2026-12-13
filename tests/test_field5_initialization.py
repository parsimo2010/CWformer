import pytest
import torch

from neural_decoder.common_parent import initialize


def checkpoint(x):
    return {
        "profile": "receiver-quiet",
        "catalog_sha256": "catalog",
        "config": {"a": 1},
        "model_state_dict": {
            "w": torch.tensor([x], dtype=torch.float32),
            "offset": torch.tensor(2),
        },
    }


def test_fraction_preserves_identical_buffers_and_original_parent():
    left, right = checkpoint(10), checkpoint(20)
    result = initialize(left, right, 0.25)
    assert result["w"].item() == 12.5
    assert result["offset"].item() == 2
    assert left["model_state_dict"]["w"].item() == 10


@pytest.mark.parametrize("value", [-1, 0, 1, 1.1, float("nan")])
def test_fraction_bounds(value):
    with pytest.raises(ValueError):
        initialize(checkpoint(0), checkpoint(1), value)


@pytest.mark.parametrize("key", ["config", "catalog_sha256", "profile"])
def test_incompatible_parents(key):
    with pytest.raises(ValueError):
        initialize(checkpoint(0), {**checkpoint(1), key: None}, 0.5)


def test_previous_checkpoints_omit_optional_context():
    old, current = checkpoint(1), checkpoint(2)
    current["config"]["mark_context_frames"] = None
    assert initialize(old, current, 0.5)["w"].item() == 1.5
    current["config"]["mark_context_frames"] = 2
    with pytest.raises(ValueError):
        initialize(old, current, 0.5)


def test_no_implicit_broadcasting_or_nonfinite_weights():
    for value in [
        torch.tensor([[1.0]]),
        torch.tensor([float("nan")]),
        torch.tensor([1.0]).half(),
    ]:
        row = checkpoint(0)
        row["model_state_dict"]["w"] = value
        with pytest.raises(ValueError):
            initialize(row, checkpoint(1), 0.5)
    row = checkpoint(0)
    row["model_state_dict"]["offset"] *= 2
    with pytest.raises(ValueError):
        initialize(row, checkpoint(2), 0.5)
