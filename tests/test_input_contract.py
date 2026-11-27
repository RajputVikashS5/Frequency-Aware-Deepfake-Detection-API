import pytest

from backend.app.input_contract import InputContract


def test_input_contract_requires_source_resolution():
    with pytest.raises(ValueError, match="source_resolution"):
        InputContract.from_meta({"model_input_size": 224, "task": "cifake"})


def test_training_contract_reads_resolution_from_dataset_card(tmp_path):
    (tmp_path / "dataset-card.json").write_text(
        '{"image_dimensions": "32x32"}',
        encoding="utf-8",
    )

    contract = InputContract.for_training(tmp_path, task="cifake")

    assert contract.source_resolution == (32, 32)
    assert contract.model_input_size == (224, 224)


def test_input_contract_domain_boundary_and_warning_text():
    contract = InputContract(
        source_resolution=(32, 32),
        model_input_size=(224, 224),
        task="cifake",
    )

    assert contract.in_domain(128, 512) is True
    assert contract.in_domain(129, 512) is False
    assert contract.warning(128, 512) is None
    warning = contract.warning(129, 512)
    assert warning is not None
    assert "129x512" in warning
    assert "32x32" in warning
    assert "224x224" in warning
    assert "inconclusive" in warning
