"""Robomimic environment with randomized cameras and camera-frame point maps."""

import numpy as np
import robosuite

from robomimic.envs.env_robosuite import EnvRobosuite
import robomimic.utils.obs_utils as ObsUtils
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix
from robosuite.utils.mjmod import CameraModder


class PointMapModality(ObsUtils.Modality):
    """Unscaled three-channel camera-frame XYZ observations."""

    name = "pointmap"

    @classmethod
    def _default_obs_processor(cls, obs):
        return ObsUtils.process_frame(frame=obs, channel_dim=3, scale=None)

    @classmethod
    def _default_obs_unprocessor(cls, obs):
        return ObsUtils.unprocess_frame(frame=obs, channel_dim=3, scale=None)


class EnvRobometer(EnvRobosuite):
    """Robosuite environment with independently selectable point-map observations."""

    def __init__(
        self,
        *args,
        use_pointmap_obs=False,
        position_perturbation_size=0.01,
        rotation_perturbation_size=0.087,
        fovy_perturbation_size=5.0,
        random_state=None,
        **kwargs,
    ):
        self.use_pointmap_obs = use_pointmap_obs
        super().__init__(*args, **kwargs)

        camera_names = list(self.env.camera_names)
        self._modder_kwargs = dict(
            camera_names=camera_names,
            random_state=random_state if random_state is not None else np.random.RandomState(),
            position_perturbation_size=position_perturbation_size,
            rotation_perturbation_size=rotation_perturbation_size,
            fovy_perturbation_size=fovy_perturbation_size,
        )
        modder = CameraModder(self.env.sim, **self._modder_kwargs)
        self._camera_defaults = {
            camera: {key: np.array(value, copy=True) for key, value in attrs.items()}
            for camera, attrs in modder._defaults.items()
        }
        self._rays = {}

    @classmethod
    def create_for_data_processing(
        cls,
        env_name,
        camera_names,
        camera_height,
        camera_width,
        reward_shaping,
        render=None,
        render_offscreen=None,
        use_image_obs=None,
        use_depth_obs=None,
        use_pointmap_obs=None,
        position_perturbation_size=0.01,
        rotation_perturbation_size=0.087,
        fovy_perturbation_size=5.0,
        random_state=None,
        **kwargs,
    ):
        """
        Create environment for processing datasets, which includes extracting
        observations, labeling dense / sparse rewards, and annotating dones in
        transitions.

        Args:
            env_name (str): name of environment
            camera_names (list of str): camera names for visual observations
            camera_height (int): camera height for all cameras
            camera_width (int): camera width for all cameras
            reward_shaping (bool): if True, use shaped environment rewards
            render (bool or None): optionally override on-screen rendering
            render_offscreen (bool or None): optionally override off-screen rendering
            use_image_obs (bool or None): if True, return RGB observations
            use_depth_obs (bool or None): if True, return depth observations
            use_pointmap_obs (bool or None): if True, return point-map observations
        """
        is_v1 = robosuite.__version__.split(".")[0] == "1"
        has_camera = len(camera_names) > 0
        use_image_obs = has_camera if use_image_obs is None else use_image_obs
        use_depth_obs = False if use_depth_obs is None else use_depth_obs
        use_pointmap_obs = False if use_pointmap_obs is None else use_pointmap_obs

        new_kwargs = {
            "reward_shaping": reward_shaping,
        }

        if has_camera:
            if is_v1:
                new_kwargs["camera_names"] = list(camera_names)
                new_kwargs["camera_heights"] = camera_height
                new_kwargs["camera_widths"] = camera_width
            else:
                assert len(camera_names) == 1
                new_kwargs["camera_name"] = camera_names[0]
                new_kwargs["camera_height"] = camera_height
                new_kwargs["camera_width"] = camera_width

        kwargs.update(new_kwargs)

        # Initialize observation utilities with all requested visual modalities.
        image_modalities = list(camera_names)
        depth_modalities = list(camera_names)
        pointmap_modalities = list(camera_names)
        if is_v1:
            image_modalities = ["{}_image".format(camera) for camera in camera_names]
            depth_modalities = ["{}_depth".format(camera) for camera in camera_names]
            pointmap_modalities = ["{}_pointmap".format(camera) for camera in camera_names]
        elif has_camera:
            assert len(image_modalities) == 1
            image_modalities = ["image"]
            depth_modalities = ["depth"]
            pointmap_modalities = ["pointmap"]

        obs_modality_specs = {"obs": {"low_dim": []}}
        if use_image_obs:
            obs_modality_specs["obs"]["rgb"] = image_modalities
        if use_depth_obs:
            obs_modality_specs["obs"]["depth"] = depth_modalities
        if use_pointmap_obs:
            obs_modality_specs["obs"][PointMapModality.name] = pointmap_modalities
        ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs)

        # Point maps require camera and depth rendering internally, even when those
        # modalities are not requested in the returned observation dictionary.
        needs_camera_obs = use_image_obs or use_depth_obs or use_pointmap_obs
        needs_depth_obs = use_depth_obs or use_pointmap_obs

        # Images are not postprocessed because this factory is used for saving data.
        return cls(
            env_name=env_name,
            render=False if render is None else render,
            render_offscreen=needs_camera_obs if render_offscreen is None else render_offscreen,
            use_image_obs=needs_camera_obs,
            use_depth_obs=needs_depth_obs,
            use_pointmap_obs=use_pointmap_obs,
            postprocess_visual_obs=False,
            position_perturbation_size=position_perturbation_size,
            rotation_perturbation_size=rotation_perturbation_size,
            fovy_perturbation_size=fovy_perturbation_size,
            random_state=random_state,
            **kwargs,
        )

    def _randomize_cameras(self):
        modder = CameraModder(self.env.sim, **self._modder_kwargs)
        modder._defaults = self._camera_defaults
        modder.restore_defaults()
        modder.randomize()
        self.env.sim.forward()

    def reset(self):
        self.env.reset()
        self._randomize_cameras()
        return self.get_observation()

    def reset_to(self, state):
        observation = super().reset_to(state)
        self._randomize_cameras()
        return self.get_observation() if observation is not None else None

    def get_pointmap(self, camera, depth):
        """Project metric depth into an XYZ map in the camera frame."""
        height, width = depth.shape[:2]
        intrinsic = get_camera_intrinsic_matrix(self.env.sim, camera, height, width)
        key = (height, width, intrinsic[0, 0], intrinsic[1, 1])
        if camera not in self._rays or self._rays[camera][0] != key:
            x, y = np.meshgrid(np.arange(width), np.arange(height))
            pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
            self._rays[camera] = key, pixels @ np.linalg.inv(intrinsic).T
        return self._rays[camera][1] * depth[..., :1]

    def _add_pointmap_observations(self, di):
        """Add point maps to a raw robosuite observation dictionary."""
        pointmap_observations = {}
        depth_observations = {}

        for k in di:
            if self._is_v1:
                if not k.endswith("_depth"):
                    continue
                camera_name = k[:-6]
                pointmap_key = "{}_pointmap".format(camera_name)
            else:
                if k != "depth":
                    continue
                camera_name = self.env.camera_name
                pointmap_key = "pointmap"

            if (pointmap_key not in ObsUtils.OBS_KEYS_TO_MODALITIES) or (not ObsUtils.key_is_obs_modality(key=pointmap_key, obs_modality=PointMapModality.name)):
                continue
           
            depth = di[k][::-1]
            if len(depth.shape) == 2:
                depth = depth[..., None]
            assert len(depth.shape) == 3
            depth = self.get_real_depth_map(depth)
            depth_observations[k] = depth
            pointmap_observations[pointmap_key] = self.get_pointmap(
                camera=camera_name,
                depth=depth,
            ).astype(np.float32, copy=False)

        di = dict(di)
        di.update(pointmap_observations)
        return di, depth_observations

    def get_observation(self, di=None):
        """
        Get the current environment observation dictionary, including point maps.

        Args:
            di (dict): raw observation dictionary from robosuite. If not provided,
                observations are queried directly from the environment.

        Returns:
            dict: processed RGB, depth, point-map, object, and robot observations.
        """
        if di is None:
            di = self.env._get_observations(force_update=True) if self._is_v1 else self.env._get_observation()
        depth_observations = {}
        if self.use_pointmap_obs:
            di, depth_observations = self._add_pointmap_observations(di)

        ret = {}
        for k in di:
            if (k in ObsUtils.OBS_KEYS_TO_MODALITIES) and ObsUtils.key_is_obs_modality(key=k, obs_modality="rgb"):
                # By default images from MuJoCo are flipped in height.
                ret[k] = di[k][::-1]
                if self.postprocess_visual_obs:
                    ret[k] = ObsUtils.process_obs(obs=ret[k], obs_key=k)
            elif (k in ObsUtils.OBS_KEYS_TO_MODALITIES) and ObsUtils.key_is_obs_modality(key=k, obs_modality="depth"):
                # By default depth images from MuJoCo are flipped in height.
                if k in depth_observations:
                    ret[k] = depth_observations[k]
                else:
                    ret[k] = di[k][::-1]
                    if len(ret[k].shape) == 2:
                        ret[k] = ret[k][..., None]
                    assert len(ret[k].shape) == 3
                    # Scale entries in the depth map to correspond to real distance.
                    ret[k] = self.get_real_depth_map(ret[k])
                if self.postprocess_visual_obs:
                    ret[k] = ObsUtils.process_obs(obs=ret[k], obs_key=k)
            elif (k in ObsUtils.OBS_KEYS_TO_MODALITIES) and ObsUtils.key_is_obs_modality(key=k, obs_modality="pointmap"):
                ret[k] = di[k]
                if self.postprocess_visual_obs:
                    ret[k] = ObsUtils.process_obs(obs=ret[k], obs_key=k)

        # "object" key contains object information.
        ret["object"] = np.array(di["object-state"])

        if self._is_v1:
            for robot in self.env.robots:
                # Add all robot-arm-specific observations. The (k not in ret) check
                # prevents wrist images from being added a second time.
                pf = robot.robot_model.naming_prefix
                for k in di:
                    if (
                        k.startswith(pf)
                        and (k not in ret)
                        and (not k.endswith("proprio-state"))
                    ):
                        ret[k] = np.array(di[k])
        else:
            # Minimal proprioception for older versions of robosuite.
            ret["proprio"] = np.array(di["robot-state"])
            ret["eef_pos"] = np.array(di["eef_pos"])
            ret["eef_quat"] = np.array(di["eef_quat"])
            ret["gripper_qpos"] = np.array(di["gripper_qpos"])
        return ret

    def close(self):
        self.env.close()
