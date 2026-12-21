from hydra import initialize, compose
from omegaconf import OmegaConf


def test_compose():
    with initialize(version_base=None, config_path="../rgmt/configs"):
        cfg = compose(config_name="train")
    assert cfg.env.num_envs > 0
    assert cfg.network.n_embd == 128
    assert cfg.algo.lr > 0
    assert cfg.env.K == 9 and cfg.env.L == 10
    assert cfg.mirror_augment is False      # augmentation is opt-in


# ---- recipes as experiment configs ------------------------------------------


def _compose(*overrides):
    with initialize(version_base=None, config_path="../rgmt/configs"):
        return compose(config_name="train", overrides=list(overrides))


def _flat(node, prefix=""):
    out = {}
    for key, value in node.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, path + "."))
        else:
            out[path] = value
    return out


def test_base_config_declares_every_key_a_recipe_sets():
    cfg = _compose()
    assert cfg.env.gains is None                 # null = use env.kp / env.kd as given
    assert cfg.env.action_filter_alpha == 1.0 and cfg.env.body_frame_ang_vel is False
    assert cfg.algo.entropy_final is None and cfg.algo.entropy_anneal_frac == 0.3
    assert cfg.eval.mining_boost == 3.0
    assert cfg.nebo_store is True


def test_medium_recipe_composes():
    cfg = _compose("+experiment=medium", "motion_cache=cache/")
    assert cfg.experiment_name == "rgmt_medium" and cfg.motion_cache == "cache/"
    assert cfg.env.gains == "leg_weighted" and cfg.env.effort_limits == "urdf"
    assert (cfg.algo.iterations, cfg.env.num_envs) == (34000, 8192)
    assert cfg.eval.split_json == "rgmt/data/splits/medium.json"
    assert cfg.nebo_store is True


def test_medium_v2_changes_only_the_plant_v2_keys():
    v1 = _flat(OmegaConf.to_container(_compose("+experiment=medium")))
    v2 = _flat(OmegaConf.to_container(_compose("+experiment=medium_v2")))
    assert set(v1) == set(v2)
    assert {k for k in v1 if v1[k] != v2[k]} == {
        "experiment_name", "env.gains", "env.body_frame_ang_vel",
        "env.dr.effort_scale_range", "eval.split_json",
    }
    assert v2["env.gains"] == "caps:0.15" and v2["env.dr.effort_scale_range"] == [0.9, 1.2]
    assert v2["eval.split_json"] == "rgmt/data/splits/medium_v9.json"


def test_smoke_run_shrinks_a_recipe_without_touching_its_plant():
    full = _flat(OmegaConf.to_container(_compose("+experiment=medium_v2")))
    smoke = _flat(OmegaConf.to_container(_compose("+experiment=medium_v2", "+run=smoke")))
    assert {k for k in full if full[k] != smoke[k]} == {
        "experiment_name", "nebo_store", "env.num_envs", "algo.iterations",
        "eval.every", "eval.robust_every", "eval.robust_repeats",
    }
    assert (smoke["algo.iterations"], smoke["env.num_envs"]) == (12, 256)
    assert smoke["experiment_name"] == "smoke" and smoke["nebo_store"] is False


def test_command_line_overrides_beat_the_recipe():
    cfg = _compose("+experiment=medium_v2", "+run=smoke", "experiment_name=mine", "algo.lr=1e-3")
    assert cfg.experiment_name == "mine" and cfg.algo.lr == 1e-3

