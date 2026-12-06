import json
import math
import os

import pytest

from viam_training_kit import env, metrics
from viam_training_kit.args import shell_words, unquote, words
from viam_training_kit.gcs import bucket_from_mount


def test_args_strip_viam_shell_quotes():
    assert unquote(" 'a b' ") == "a b"
    assert words("'wrist scene'") == ["wrist", "scene"]
    assert shell_words("'--a=1 --b=\"x y\"'") == ["--a=1", "--b=x y"]


def test_bucket_from_mount():
    assert bucket_from_mount("/gcs/viam-custom-training-org/org/model/v1/ts") == "viam-custom-training-org"
    assert bucket_from_mount("gs://b/x") == "b"


def test_small_shm_disables_nccl_shm(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "SHM", tmp_path)
    monkeypatch.setattr(env.shutil, "disk_usage", lambda p: type("U", (), {"total": 64 << 20})())
    monkeypatch.setenv("NCCL_SHM_DISABLE", "x")
    monkeypatch.delenv("NCCL_SHM_DISABLE")  # registered, so teardown restores the pre-test state
    assert env.small_shm() is True
    assert os.environ["NCCL_SHM_DISABLE"] == "1"


def test_large_shm_is_fine(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "SHM", tmp_path)
    monkeypatch.setattr(env.shutil, "disk_usage", lambda p: type("U", (), {"total": 2 << 30})())
    assert env.small_shm() is False


@pytest.mark.video
def test_auto_vcodec_picks_a_codec_that_encodes():
    pytest.importorskip("av")
    assert env.choose_vcodec("libsvtav1") == "libsvtav1"
    assert env.choose_vcodec("auto") in env.VCODEC_CANDIDATES


def test_model_metrics_keeps_finite_numbers_as_lists(tmp_path):
    rows = [{"loss": 1.0, "lr": True}, {"loss": math.nan}, {"loss": 0.5, "other": 3}]
    path = metrics.write_model_metrics(tmp_path, rows, ("loss", "lr"))
    assert json.loads(path.read_text()) == {"loss": [1.0, 0.5]}
