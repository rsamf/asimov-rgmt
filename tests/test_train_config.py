"""Config-to-run glue in rgmt.train: gains profiles and nebo storage."""
import os

import pytest
from omegaconf import OmegaConf

from rgmt.data.joint_map import ASIMOV_ACTUATED_JOINT_NAMES
from rgmt.env.gains import gains_profile
from rgmt.train import apply_nebo_store, resolve_gains, resolve_repo_path

N = len(ASIMOV_ACTUATED_JOINT_NAMES)


def _cfg(**env):
    return OmegaConf.create({"env": {"kp": 100.0, "kd": 5.0, **env}})


@pytest.mark.parametrize("name", ["leg_weighted", "caps_v2", "caps:0.15"])
def test_resolve_gains_pins_the_profile_as_numbers(name):
    cfg = _cfg(gains=name)
    resolve_gains(cfg)
    kp, kd = gains_profile(name)
    assert list(cfg.env.kp) == kp and list(cfg.env.kd) == kd
    assert len(cfg.env.kp) == N and cfg.env.gains == name
    # numbers, so a checkpoint is self-describing whatever the profile later means
    assert all(isinstance(v, float) for v in OmegaConf.to_container(cfg.env.kp))


def test_resolve_gains_null_keeps_kp_and_kd():
    cfg = _cfg(gains=None)
    resolve_gains(cfg)
    assert cfg.env.kp == 100.0 and cfg.env.kd == 5.0


def test_resolve_gains_tolerates_configs_without_the_key():
    cfg = _cfg()
    resolve_gains(cfg)
    assert cfg.env.kp == 100.0 and "gains" not in cfg.env


def test_resolve_gains_rejects_unknown_profiles():
    with pytest.raises(ValueError, match="unknown gains profile"):
        resolve_gains(_cfg(gains="stiff"))


def test_nebo_store_false_turns_storage_off(monkeypatch):
    monkeypatch.delenv("NEBO_NO_STORE", raising=False)
    apply_nebo_store(OmegaConf.create({"nebo_store": False}))
    assert os.environ["NEBO_NO_STORE"] == "1"


@pytest.mark.parametrize("cfg", [{"nebo_store": True}, {}])
def test_nebo_store_default_leaves_the_environment_alone(cfg, monkeypatch):
    monkeypatch.delenv("NEBO_NO_STORE", raising=False)
    apply_nebo_store(OmegaConf.create(cfg))
    assert "NEBO_NO_STORE" not in os.environ


def test_repo_relative_paths_work_from_any_directory(tmp_path, monkeypatch):
    from pathlib import Path
    repo = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(tmp_path)
    # a recipe's split path is relative to the repo root, wherever training is launched from
    assert resolve_repo_path("rgmt/data/splits/medium.json") == str(repo / "rgmt/data/splits/medium.json")
    # a file that exists relative to the working directory wins
    (tmp_path / "local.json").write_text("{}")
    assert resolve_repo_path("local.json") == "local.json"
    # absolute, unset and unknown paths pass through untouched
    assert resolve_repo_path("/abs/split.json") == "/abs/split.json"
    assert resolve_repo_path(None) is None
    assert resolve_repo_path("nowhere.json") == "nowhere.json"

