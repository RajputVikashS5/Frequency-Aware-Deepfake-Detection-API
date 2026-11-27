import numpy as np
import pytest
import torch

from backend.training.checkpoint_io import load_checkpoint, save_checkpoint, to_builtin


def test_to_builtin_converts_numpy_and_zero_dim_tensors():
    assert to_builtin(np.float32(1.25)) == 1.25
    assert isinstance(to_builtin(np.int64(7)), int)
    assert to_builtin(torch.tensor(3.5)) == 3.5
    assert to_builtin({
        "outer": [np.int64(2), (torch.tensor(4), np.float32(0.5))],
    }) == {
        "outer": [2, (4, 0.5)],
    }


def test_save_and_load_round_trip_tiny_linear(tmp_path):
    path = tmp_path / "linear.pt"
    model = torch.nn.Linear(3, 2)
    save_checkpoint(path, model, {
        "config": {"task": "test", "model_input_size": np.int64(224)},
        "epoch": np.int64(2),
        "val_metrics": {"accuracy": np.float32(0.75)},
    })

    payload = load_checkpoint(path)
    assert set(payload["model_state"])
    assert payload["config"]["model_input_size"] == 224
    assert payload["epoch"] == 2
    assert payload["val_metrics"]["accuracy"] == 0.75


def test_load_checkpoint_rejects_numpy_scalar(tmp_path):
    path = tmp_path / "unsafe-metadata.pt"
    torch.save({
        "model_state": torch.nn.Linear(2, 1).state_dict(),
        "config": {"metric": np.float32(0.9)},
    }, path)

    with pytest.raises(ValueError, match="Unable to safely load checkpoint"):
        load_checkpoint(path)
