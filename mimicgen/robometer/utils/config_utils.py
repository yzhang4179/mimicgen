"""Configure Robometer observations and per-reset camera randomization."""

import mimicgen.utils.config_utils as MG_ConfigUtils


DEFAULT_USE_DEPTH_OBS = False
DEFAULT_USE_POINTMAP_OBS = False
DEFAULT_CAMERA_RANDOMIZATION = dict(
    randomize_on_reset=False,
    position_perturbation_size=0.01,
    rotation_perturbation_size=0.087,
    fovy_perturbation_size=5.0,
)
DEFAULT_OBS_SETTINGS = dict(
    use_depth_obs=DEFAULT_USE_DEPTH_OBS,
    use_pointmap_obs=DEFAULT_USE_POINTMAP_OBS,
    camera_randomization=DEFAULT_CAMERA_RANDOMIZATION,
)


def set_obs_settings(
    generator,
    group,
    collect_obs,
    camera_names,
    camera_height,
    camera_width,
    use_depth_obs=DEFAULT_USE_DEPTH_OBS,
    use_pointmap_obs=DEFAULT_USE_POINTMAP_OBS,
    randomize_camera_on_reset=DEFAULT_CAMERA_RANDOMIZATION["randomize_on_reset"],
    position_perturbation_size=DEFAULT_CAMERA_RANDOMIZATION["position_perturbation_size"],
    rotation_perturbation_size=DEFAULT_CAMERA_RANDOMIZATION["rotation_perturbation_size"],
    fovy_perturbation_size=DEFAULT_CAMERA_RANDOMIZATION["fovy_perturbation_size"],
):
    """Set visual observations and camera perturbations for Robometer."""
    MG_ConfigUtils.set_obs_settings(
        generator=generator,
        group=group,
        collect_obs=collect_obs,
        camera_names=camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
    )
    generator.add_param(
        key="obs.use_depth_obs",
        name="",
        group=group,
        values=[use_depth_obs],
    )
    generator.add_param(
        key="obs.use_pointmap_obs",
        name="",
        group=group,
        values=[use_pointmap_obs],
    )
    generator.add_param(
        key="obs.camera_randomization",
        name="",
        group=group,
        values=[dict(
            randomize_on_reset=randomize_camera_on_reset,
            position_perturbation_size=position_perturbation_size,
            rotation_perturbation_size=rotation_perturbation_size,
            fovy_perturbation_size=fovy_perturbation_size,
        )],
    )
    return generator
