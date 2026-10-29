"""The ``*-manim`` commands: the same inputs as the matplotlib commands, drawn with Manim."""

import os
import shutil

import pytest

pytest.importorskip("manim")

from moe_spam.analysis.benchmark import RECORD  # noqa: E402
from moe_spam.cli.main import main  # noqa: E402
from moe_spam.records import RecordStore  # noqa: E402
from test_cli import MOE, copy_run, train_both  # noqa: E402


def train_moe(measured):
    main(["train", "--steps", "2", "--no-video"])


def save_timings(measured):
    train_both()
    RecordStore().write_json(RECORD, measured)


def record_runs(measured):
    main(["train", "--steps", "2", "--no-video"])
    main(["train", "--steps", "2", "--experts", "1", "--no-video"])
    main(["baselines"])
    copy_run("moe_steps2", "moe")
    copy_run("dense_steps2", "dense")


@pytest.mark.parametrize("video, prepare, extra", [
    ("architecture", train_moe, []),
    ("how-it-works", train_moe, []),
    ("inference", save_timings, ["--reuse"]),
    ("model-diagram", train_moe, []),
    ("why-moe", record_runs, []),
])
def test_each_manim_command_draws_what_its_matplotlib_command_draws(tiny_project, capsys,
                                                                    measured, video, prepare,
                                                                    extra):
    prepare(measured)
    capsys.readouterr()
    folder = video.replace("-", "_")
    main([f"{video}-video", MOE, "--fps", "1", "--no-video", *extra])
    drawn = capsys.readouterr().out
    shutil.rmtree(f"frames/{folder}")  # each video's frames go to a folder of its own
    main([f"{video}-manim", MOE, "--fps", "1", "--no-video", *extra])
    assert capsys.readouterr().out == drawn  # the same inputs, and "drew N frames"
    assert not os.path.exists(f"frames/{folder}")
    assert f"drew {len(os.listdir(f'frames/{folder}_manim'))} frames" in drawn
    assert not os.path.exists(f"media/{folder}_manim.mp4")
