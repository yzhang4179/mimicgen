"""RGB dataset playback with Robometer progress annotations."""

import os
import argparse
import traceback

import cv2
import h5py
import imageio
import numpy as np

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.envs.env_base import EnvBase, EnvType


RENDER_SIZE = 512
PROGRESS_WIDTH = 1024
DEFAULT_CAMERAS = {
    EnvType.ROBOSUITE_TYPE: ["agentview"],
    EnvType.IG_MOMART_TYPE: ["rgb"],
    EnvType.GYM_TYPE: ValueError("No camera names supported for gym type env!"),
}

# Keep this order aligned with get_subtask_term_signals in
# mimicgen/env_interfaces/robosuite.py.
ROBOSUITE_SIGNAL_ORDER = {
    "MG_Coffee": ["grasp"],
    "MG_Threading": ["grasp"],
    "MG_ThreePieceAssembly": ["grasp_1", "insert_1", "grasp_2"],
    "MG_Square": ["grasp"],
    "MG_Stack": ["grasp"],
    "MG_StackThree": ["grasp_1", "stack_1", "grasp_2"],
    "MG_HammerCleanup": ["open", "grasp"],
    "MG_MugCleanup": ["open", "grasp"],
    "MG_NutAssembly": [
        "grasp_square_nut",
        "insert_square_nut",
        "grasp_round_nut",
    ],
    "MG_PickPlace": [
        "grasp_milk",
        "place_milk",
        "grasp_cereal",
        "place_cereal",
        "grasp_bread",
        "place_bread",
        "grasp_can",
    ],
    "MG_Kitchen": [
        "stove_on",
        "grasp_pot",
        "place_pot_on_stove",
        "grasp_bread",
        "place_bread_in_pot",
        "serve",
    ],
    "MG_CoffeePreparation": [
        "mug_grasp",
        "mug_place",
        "drawer_open",
        "pod_grasp",
    ],
}


def percentile_range(values, percentiles=(1., 99.)):
    """Return a finite scalar range across a sequence of arrays."""
    values = [np.asarray(value).reshape(-1) for value in values]
    values = np.concatenate(values) if len(values) > 0 else np.empty(0)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0., 1.
    lower, upper = np.percentile(values, percentiles)
    if upper <= lower:
        upper = lower + np.finfo(np.float32).eps
    return float(lower), float(upper)


def colorize_viridis(values, value_range):
    """Normalize scalar values to a clipped viridis RGB image."""
    lower, upper = value_range
    values = np.nan_to_num(values, nan=lower, neginf=lower, posinf=upper)
    normalized = np.clip((values - lower) / (upper - lower), 0., 1.)
    gray = np.rint(255. * normalized).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)[..., ::-1].copy()


def ordered_signals(traj_grp):
    if "datagen_info/subtask_term_signals" not in traj_grp:
        return {}

    datagen_info = traj_grp["datagen_info"]
    signal_grp = datagen_info["subtask_term_signals"]
    interface_name = datagen_info.attrs["env_interface_name"]
    if isinstance(interface_name, bytes):
        interface_name = interface_name.decode("utf-8")

    signal_names = ROBOSUITE_SIGNAL_ORDER[interface_name]
    return {name: signal_grp[name][()].reshape(-1) for name in signal_names}


class ProgressPlot:
    """Incrementally draw an episode progress curve with fixed [0, 1] limits."""

    def __init__(self, progress, subtask_indices, width=PROGRESS_WIDTH, height=RENDER_SIZE):
        self.progress = np.clip(np.nan_to_num(progress, nan=0., posinf=1., neginf=0.), 0., 1.)
        self.subtask_indices = np.asarray(subtask_indices, dtype=np.int64)
        assert len(self.progress) == len(self.subtask_indices) > 0
        self.width = width
        self.height = height
        self.left = 52
        self.right = width - 16
        self.top = 52
        self.bottom = height - 26
        self.points = np.array([
            (self._x(i), int(round(self.bottom - value * (self.bottom - self.top))))
            for i, value in enumerate(self.progress)
        ], dtype=np.int32)

        panel = np.full((self.height, self.width, 3), 248, dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for value in np.linspace(0., 1., 5):
            y = int(round(self.bottom - value * (self.bottom - self.top)))
            cv2.line(panel, (self.left, y), (self.right, y), (220, 224, 230), 1)
        cv2.rectangle(panel, (self.left, self.top), (self.right, self.bottom), (85, 91, 101), 1)
        cv2.putText(panel, "1.0", (10, self.top + 5), font, 0.42, (65, 70, 78), 1, cv2.LINE_AA)
        cv2.putText(panel, "0.0", (10, self.bottom + 5), font, 0.42, (65, 70, 78), 1, cv2.LINE_AA)
        cv2.putText(panel, "0", (self.left - 3, self.height - 7), font, 0.4, (65, 70, 78), 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            str(max(len(self.progress) - 1, 0)),
            (max(self.right - 26, self.left), self.height - 7),
            font,
            0.4,
            (65, 70, 78),
            1,
            cv2.LINE_AA,
        )

        boundaries = np.flatnonzero(self.subtask_indices[1:] != self.subtask_indices[:-1]) + 1
        for boundary in boundaries:
            x = self._x(boundary)
            cv2.line(panel, (x, self.top), (x, self.bottom), (150, 155, 165), 1, cv2.LINE_AA)
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(self.progress)]))
        for start, end in zip(starts, ends):
            center = self._x((start + end - 1) // 2)
            cv2.putText(
                panel,
                "S{}".format(self.subtask_indices[start]),
                (center - 8, self.top - 8),
                font,
                0.4,
                (85, 91, 101),
                1,
                cv2.LINE_AA,
            )
        self.panel = panel
        self.last_index = None

    def _x(self, index):
        denominator = max(len(self.progress) - 1, 1)
        return int(round(self.left + index * (self.right - self.left) / denominator))

    def draw(self, index):
        """Advance the curve through index and return the current panel."""
        start = 0 if self.last_index is None else self.last_index
        points = self.points[start:index + 1].reshape(-1, 1, 2)
        if len(points) > 1:
            cv2.polylines(self.panel, [points], False, (30, 104, 210), 2, cv2.LINE_AA)
        self.last_index = index

        panel = self.panel.copy()
        cv2.circle(panel, tuple(self.points[index]), 5, (220, 55, 45), -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "Progress {:.3f}   Subtask {}".format(
                self.progress[index], self.subtask_indices[index]
            ),
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (35, 39, 46),
            1,
            cv2.LINE_AA,
        )
        return panel


def _compose_frame(
    video_img,
    frame_index,
    traj_len,
    progress_plot=None,
    subtask_indices=None,
    signals=None,
    dataset_name="",
    demo_key="",
):
    if progress_plot is not None and video_img.shape[0] != progress_plot.height:
        width = int(round(video_img.shape[1] * progress_plot.height / video_img.shape[0]))
        video_img = cv2.resize(video_img, (width, progress_plot.height), interpolation=cv2.INTER_NEAREST)

    signals = {} if signals is None else signals
    if len(signals) > 0 or subtask_indices is not None:
        line_height = 28
        panel_height = 44 + line_height * (len(signals) + int(subtask_indices is not None))
        panel_width = min(video_img.shape[1], 430)
        overlay = video_img.copy()
        cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
        video_img = cv2.addWeighted(overlay, 0.68, video_img, 0.32, 0.)

        title = "{} / {}   frame {}/{}".format(dataset_name, demo_key, frame_index + 1, traj_len)
        cv2.putText(video_img, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y = 55
        if subtask_indices is not None:
            subtask_text = "subtask_ind: {}".format(int(subtask_indices[frame_index]))
            cv2.putText(video_img, subtask_text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 80), 1, cv2.LINE_AA)
            y += line_height

        for signal_name, signal_values in signals.items():
            signal_value = bool(signal_values[frame_index])
            color = (80, 230, 110) if signal_value else (230, 90, 90)
            cv2.circle(video_img, (19, y - 5), 6, color, -1, cv2.LINE_AA)
            signal_text = "{}: {}".format(signal_name, int(signal_value))
            cv2.putText(video_img, signal_text, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            y += line_height

    if progress_plot is not None:
        video_img = np.concatenate((video_img, progress_plot.draw(frame_index)), axis=1)
    return video_img


def playback_trajectory_with_env(
    env,
    initial_state,
    states,
    actions=None,
    render=False,
    video_writer=None,
    video_skip=1,
    camera_names=None,
    first=False,
    progress=None,
    subtask_indices=None,
    signals=None,
    dataset_name="",
    demo_key="",
):
    """
    Helper function to playback a single trajectory using the simulator environment.
    If @actions are not None, it will play them open-loop after loading the initial state.
    Otherwise, @states are loaded one by one.

    Args:
        env (instance of EnvBase): environment
        initial_state (dict): initial simulation state to load
        states (np.array): array of simulation states to load
        actions (np.array): if provided, play actions back open-loop instead of using @states
        render (bool): if True, render on-screen
        video_writer (imageio writer): video writer
        video_skip (int): determines rate at which environment frames are written to video
        camera_names (list): determines which camera(s) are used for rendering. Pass more than
            one to output a video with multiple camera views concatenated horizontally.
        first (bool): if True, only use the first frame of each episode.
    """
    assert isinstance(env, EnvBase)

    write_video = (video_writer is not None)
    video_count = 0
    assert not (render and write_video)

    # load the initial state
    env.reset()
    env.reset_to(initial_state)

    traj_len = states.shape[0]
    action_playback = (actions is not None)
    if action_playback:
        assert states.shape[0] == actions.shape[0]
    if progress is not None:
        assert subtask_indices is not None and len(progress) == traj_len
        progress_plot = ProgressPlot(progress, subtask_indices)
    else:
        progress_plot = None

    for i in range(traj_len):
        if action_playback:
            env.step(actions[i])
            if i < traj_len - 1:
                # check whether the actions deterministically lead to the same recorded states
                state_playback = env.get_state()["states"]
                if not np.all(np.equal(states[i + 1], state_playback)):
                    err = np.linalg.norm(states[i + 1] - state_playback)
                    print("warning: playback diverged by {} at step {}".format(err, i))
        else:
            env.reset_to({"states" : states[i]})

        # on-screen render
        if render:
            env.render(mode="human", camera_name=camera_names[0])

        # video render
        if write_video:
            if video_count % video_skip == 0:
                video_img = []
                for cam_name in camera_names:
                    video_img.append(env.render(mode="rgb_array", height=512, width=512, camera_name=cam_name))
                video_img = np.concatenate(video_img, axis=1) # concatenate horizontally
                video_writer.append_data(_compose_frame(
                    video_img=video_img,
                    frame_index=i,
                    traj_len=traj_len,
                    progress_plot=progress_plot,
                    subtask_indices=subtask_indices,
                    signals=signals,
                    dataset_name=dataset_name,
                    demo_key=demo_key,
                ))
            video_count += 1

        if first:
            break


def playback_trajectory_with_obs(
    traj_grp,
    video_writer,
    video_skip=1,
    image_names=None,
    first=False,
    progress=None,
    subtask_indices=None,
    signals=None,
    dataset_name="",
    demo_key="",
):
    """
    This function reads all RGB observations in the dataset trajectory and writes
    them into a video.

    Args:
        traj_grp (hdf5 file group): hdf5 group which corresponds to the dataset trajectory to playback
        video_writer (imageio writer): video writer
        video_skip (int): determines rate at which environment frames are written to video
        image_names (list): determines which image observations are used for rendering. Pass more than
            one to output a video with multiple image observations concatenated horizontally.
        first (bool): if True, only use the first frame of each episode.
    """
    assert image_names is not None, "error: must specify at least one image observation to use in @image_names"
    video_count = 0

    traj_len = traj_grp["actions"].shape[0]
    if progress is not None:
        assert subtask_indices is not None and len(progress) == traj_len
        progress_plot = ProgressPlot(progress, subtask_indices)
    else:
        progress_plot = None

    for i in range(traj_len):
        if video_count % video_skip == 0:
            # concatenate image obs together
            im = [traj_grp["obs/{}".format(k)][i] for k in image_names]
            video_img = np.concatenate(im, axis=1)
            video_writer.append_data(_compose_frame(
                video_img=video_img,
                frame_index=i,
                traj_len=traj_len,
                progress_plot=progress_plot,
                subtask_indices=subtask_indices,
                signals=signals,
                dataset_name=dataset_name,
                demo_key=demo_key,
            ))
        video_count += 1
        if first:
            break


def playback_dataset(args):
    # some arg checking
    write_video = (args.video_path is not None)
    assert not (args.render and write_video) # either on-screen or video but not both

    # Auto-fill camera rendering info if not specified
    if args.render_image_names is None:
        # We fill in the automatic values
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=args.dataset)
        env_type = EnvUtils.get_env_type(env_meta=env_meta)
        args.render_image_names = DEFAULT_CAMERAS[env_type]

    if args.render:
        # on-screen rendering can only support one camera
        assert len(args.render_image_names) == 1

    if args.use_obs:
        assert write_video, "playback with observations can only write to video"
        assert not args.use_actions, "playback with observations is offline and does not support action playback"

    # create environment only if not playing back with observations
    if not args.use_obs:
        # need to make sure ObsUtils knows which observations are images, but it doesn't matter
        # for playback since observations are unused. Pass a dummy spec here.
        dummy_spec = dict(
            obs=dict(
                    low_dim=["robot0_eef_pos"],
                    rgb=[],
                ),
        )
        ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs=dummy_spec)

        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=args.dataset)
        env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=args.render, render_offscreen=write_video)

        # some operations for playback are robosuite-specific, so determine if this environment is a robosuite env
        is_robosuite_env = EnvUtils.is_robosuite_env(env_meta)

    f = h5py.File(args.dataset, "r")

    # list of all demonstration episodes (sorted in increasing number order)
    if args.filter_key is not None:
        print("using filter key: {}".format(args.filter_key))
        demos = [elem.decode("utf-8") for elem in np.array(f["mask/{}".format(args.filter_key)])]
    else:
        demos = list(f["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]

    # maybe reduce the number of demonstrations to playback
    if args.n is not None:
        demos = demos[:args.n]

    # maybe dump video
    video_writer = None
    if write_video:
        video_writer = imageio.get_writer(args.video_path, fps=20)

    dataset_name = os.path.splitext(os.path.basename(args.dataset))[0]
    for ind in range(len(demos)):
        ep = demos[ind]
        print("Playing back episode: {}".format(ep))
        traj_grp = f["data/{}".format(ep)]
        traj_len = traj_grp["actions"].shape[0]
        signals = ordered_signals(traj_grp)
        assert all(len(values) == traj_len for values in signals.values())

        progress = None
        if "datagen_info/robometer_progress" in traj_grp:
            progress = traj_grp["datagen_info/robometer_progress"][()].reshape(-1)
            assert len(progress) == traj_len

        if "datagen_info/robometer_subtask_index" in traj_grp:
            subtask_indices = traj_grp["datagen_info/robometer_subtask_index"][()].reshape(-1)
            assert len(subtask_indices) == traj_len
        else:
            subtask_indices = None

        if args.use_obs:
            playback_trajectory_with_obs(
                traj_grp=traj_grp,
                video_writer=video_writer,
                video_skip=args.video_skip,
                image_names=args.render_image_names,
                first=args.first,
                progress=progress,
                subtask_indices=subtask_indices,
                signals=signals,
                dataset_name=dataset_name,
                demo_key=ep,
            )
            continue

        # prepare initial state to reload from
        states = f["data/{}/states".format(ep)][()]
        initial_state = dict(states=states[0])
        if is_robosuite_env:
            initial_state["model"] = f["data/{}".format(ep)].attrs["model_file"]

        # supply actions if using open-loop action playback
        actions = None
        if args.use_actions:
            actions = f["data/{}/actions".format(ep)][()]

        playback_trajectory_with_env(
            env=env,
            initial_state=initial_state,
            states=states,
            actions=actions,
            render=args.render,
            video_writer=video_writer,
            video_skip=args.video_skip,
            camera_names=args.render_image_names,
            first=args.first,
            progress=progress,
            subtask_indices=subtask_indices,
            signals=signals,
            dataset_name=dataset_name,
            demo_key=ep,
        )

    f.close()
    if write_video:
        video_writer.close()


def make_dataset_video(
    dataset_path,
    video_path,
    num_render=None,
    render_image_names=None,
    use_obs=False,
    video_skip=1,
):
    """Set up Robometer arguments and render a generated dataset video."""
    print("\nmake_dataset_video(\n\tdataset_path={},\n\tvideo_path={},{}\n)".format(
        dataset_path,
        video_path,
        "\n\tnum_render={},".format(num_render) if num_render is not None else "",
    ))
    playback_args = argparse.Namespace()
    playback_args.dataset = dataset_path
    playback_args.filter_key = None
    playback_args.n = num_render
    playback_args.use_obs = use_obs
    playback_args.use_actions = False
    playback_args.render = False
    playback_args.video_path = video_path
    playback_args.video_skip = video_skip
    playback_args.render_image_names = render_image_names
    if (render_image_names is None):
        # default robosuite
        playback_args.render_image_names = ["agentview"]
    playback_args.first = False

    try:
        playback_dataset(playback_args)
    except Exception as e:
        res_str = "playback failed with error:\n{}\n\n{}".format(e, traceback.format_exc())
        print(res_str)
