from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import train_with_resolution_augmentation as runner


def _arguments(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--task",
        "cifake",
        "--manifest-dir",
        str(tmp_path / "manifests"),
        "--output-dir",
        str(tmp_path / "output"),
        *extra,
    ]


def test_dry_run_prints_three_commands_in_order_without_running(tmp_path, capsys):
    with patch.object(runner.subprocess, "run") as run:
        result = runner.main(_arguments(tmp_path, "--dry-run"))

    output = capsys.readouterr().out
    assert result == 0
    assert output.index("Stage: RGB") < output.index("Stage: FFT") < output.index("Stage: Fusion")
    assert output.count(f"cwd: {runner.repository_root()}") == 3
    assert "backend.training.rgb_baseline" in output
    assert "backend.training.fft_baseline" in output
    assert "backend.training.fusion_baseline" in output
    assert "--model-type resnet18" in output
    assert "--resolution-augmentation" not in output
    assert not (tmp_path / "output").exists()
    run.assert_not_called()


def test_nonzero_rgb_exit_stops_later_stages(tmp_path):
    with patch.object(
        runner.subprocess, "run", return_value=SimpleNamespace(returncode=17)
    ) as run:
        result = runner.main(_arguments(tmp_path))

    assert result == 17
    assert run.call_count == 1
    assert "backend.training.rgb_baseline" in run.call_args.args[0]
    assert run.call_args.kwargs["cwd"] == runner.repository_root()


def test_successful_rgb_stage_continues_through_fft_and_fusion(tmp_path):
    with patch.object(
        runner.subprocess,
        "run",
        side_effect=[SimpleNamespace(returncode=0) for _ in range(3)],
    ) as run:
        result = runner.main(_arguments(tmp_path))

    assert result == 0
    commands = [call.args[0] for call in run.call_args_list]
    assert [command[2] for command in commands] == [
        "backend.training.rgb_baseline",
        "backend.training.fft_baseline",
        "backend.training.fusion_baseline",
    ]
    assert all(call.kwargs["cwd"] == runner.repository_root() for call in run.call_args_list)


def test_repository_root_is_folder_containing_scripts():
    assert runner.repository_root() == Path(runner.__file__).resolve().parents[1]


def test_width_multiplier_other_than_one_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit) as raised:
        runner.main(_arguments(tmp_path, "--width-multiplier", "2"))

    assert raised.value.code == 2
    assert "width_multiplier must be 1" in capsys.readouterr().err


def test_resolution_augmentation_boolean_option_enables_and_disables_flag(
    tmp_path, capsys
):
    with patch.object(runner.subprocess, "run") as run:
        runner.main(_arguments(tmp_path, "--resolution-augmentation", "--dry-run"))
        enabled_output = capsys.readouterr().out
        runner.main(_arguments(tmp_path, "--no-resolution-augmentation", "--dry-run"))
        disabled_output = capsys.readouterr().out

    assert "--resolution-augmentation" in enabled_output
    assert "--resolution-augmentation" not in disabled_output
    run.assert_not_called()
