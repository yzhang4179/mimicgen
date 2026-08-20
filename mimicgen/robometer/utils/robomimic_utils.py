"""Utilities for creating Robometer environments from robomimic metadata."""

from copy import deepcopy

import robomimic.utils.env_utils as EnvUtils

from mimicgen.robometer.robosuite import EnvRobometer
from mimicgen.utils.misc_utils import deep_update


def create_robometer_env(
    env_meta,
    env_name=None,
    env_class=None,
    robot=None,
    gripper=None,
    env_meta_update_kwargs=None,
    camera_names=None,
    camera_height=84,
    camera_width=84,
    render=None,
    render_offscreen=None,
    use_image_obs=None,
    use_depth_obs=None,
    use_pointmap_obs=None,
    randomize_camera_on_reset=True,
    position_perturbation_size=0.01,
    rotation_perturbation_size=0.087,
    fovy_perturbation_size=5.0,
    random_state=None,
):
    """Create an EnvRobometer from robomimic-compatible environment metadata."""
    env_meta = deepcopy(env_meta)
    assert EnvUtils.is_robosuite_env(env_meta)

    # Maybe override settings in environment metadata.
    if env_name is not None:
        env_meta["env_name"] = env_name
    if robot is not None:
        assert robot in ["IIWA", "Sawyer", "UR5e", "Panda", "Jaco", "Kinova3"]
        env_meta["env_kwargs"]["robots"] = [robot]
    if gripper is not None:
        assert gripper in [
            "PandaGripper",
            "RethinkGripper",
            "Robotiq85Gripper",
            "Robotiq140Gripper",
        ]
        env_meta["env_kwargs"]["gripper_types"] = [gripper]

    if env_meta_update_kwargs is not None:
        deep_update(env_meta, env_meta_update_kwargs)

    if camera_names is None:
        camera_names = []
    if env_class is None:
        env_class = EnvRobometer

    # Mirror EnvUtils.create_env_for_data_processing while forwarding the
    # Robometer-only observation and camera arguments.
    env_kwargs = deepcopy(env_meta["env_kwargs"])
    env_kwargs.pop("env_name", None)
    env_kwargs.pop("camera_names", None)
    env_kwargs.pop("camera_height", None)
    env_kwargs.pop("camera_width", None)
    env_kwargs.pop("reward_shaping", None)
    env_kwargs.pop("render", None)
    env_kwargs.pop("render_offscreen", None)
    env_kwargs.pop("use_image_obs", None)
    env_kwargs.pop("use_depth_obs", None)
    env_kwargs.pop("use_pointmap_obs", None)
    env_kwargs.pop("randomize_camera_on_reset", None)
    env_kwargs.pop("position_perturbation_size", None)
    env_kwargs.pop("rotation_perturbation_size", None)
    env_kwargs.pop("fovy_perturbation_size", None)
    env_kwargs.pop("random_state", None)

    env = env_class.create_for_data_processing(
        env_name=env_meta["env_name"],
        camera_names=camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
        reward_shaping=False,
        render=render,
        render_offscreen=render_offscreen,
        use_image_obs=use_image_obs,
        use_depth_obs=use_depth_obs,
        use_pointmap_obs=use_pointmap_obs,
        randomize_camera_on_reset=randomize_camera_on_reset,
        position_perturbation_size=position_perturbation_size,
        rotation_perturbation_size=rotation_perturbation_size,
        fovy_perturbation_size=fovy_perturbation_size,
        random_state=random_state,
        **env_kwargs,
    )
    EnvUtils.check_env_version(env, env_meta)
    return env
