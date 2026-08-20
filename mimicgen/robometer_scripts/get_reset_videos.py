"""Render RGB, depth, and point-map videos from randomized task resets.

Examples (from the MimicGen repository root):

    python mimicgen/robometer_scripts/get_reset_videos.py \
        --dataset-folder datasets/source \
        --output-folder mimicgen_reset_vids

    python mimicgen/robometer_scripts/get_reset_videos.py \
        --tasks square stack \
        --num-resets 20 \
        --position-perturbation-size 0.01 \
        --rotation-perturbation-size 0.087 \
        --fovy-perturbation-size 5.0 \
        --seed 42
"""
import os
import argparse
import imageio
import numpy as np
from tqdm import tqdm

import mimicgen.robometer.utils.robomimic_utils as RobometerUtils
import mimicgen.robometer.utils.viz_utils as VizUtils
from mimicgen.robometer.robosuite import EnvRobometer
from robomimic.utils.file_utils import get_env_metadata_from_dataset

# base output folder
OUTPUT_FOLDER = "mimicgen_reset_vids/"

# number of resets to view per task
NUM_RESETS = 10

# store info for each dataset and environment
DATASET_INFOS = [
    # core datasets
    dict(
        name="hammer_cleanup",
        envs=["HammerCleanup_D0", "HammerCleanup_D1"],
    ),
    dict(
        name="kitchen",
        envs=["Kitchen_D0", "Kitchen_D1"],
    ),
    dict(
        name="coffee",
        envs=["Coffee_D0", "Coffee_D1", "Coffee_D2"],
    ),
    dict(
        name="coffee_preparation",
        envs=["CoffeePreparation_D0", "CoffeePreparation_D1"],
    ),
    dict(
        name="nut_assembly",
        envs=["NutAssembly_D0"],
        robots=["Sawyer"],
    ),
    dict(
        name="mug_cleanup",
        envs=["MugCleanup_D0", "MugCleanup_D1"],
    ),
    dict(
        name="pick_place",
        envs=["PickPlace_D0"],
        robots=["Sawyer"],
    ),
    dict(
        name="square",
        envs=["Square_D0", "Square_D1", "Square_D2"],
    ),
    dict(
        name="stack",
        envs=["Stack_D0", "Stack_D1"],
    ),
    dict(
        name="stack_three",
        envs=["StackThree_D0", "StackThree_D1"],
    ),
    dict(
        name="threading",
        envs=["Threading_D0", "Threading_D1", "Threading_D2"],
    ),
    dict(
        name="three_piece_assembly",
        envs=["ThreePieceAssembly_D0", "ThreePieceAssembly_D1", "ThreePieceAssembly_D2"],
    ),

    # object transfer datasets
    dict(
        name="mug_cleanup",
        envs=["MugCleanup_O1", "MugCleanup_O2"],
    ),

    # robot transfer datasets
    dict(
        name="square",
        envs=["Square_D0", "Square_D0", "Square_D0"],
        robots=["Sawyer", "IIWA", "UR5e"],
        grippers=["RethinkGripper", "Robotiq85Gripper", "Robotiq85Gripper"],
    ),
    dict(
        name="square",
        envs=["Square_D1", "Square_D1", "Square_D1"],
        robots=["Sawyer", "IIWA", "UR5e"],
        grippers=["RethinkGripper", "Robotiq85Gripper", "Robotiq85Gripper"],
    ),
    dict(
        name="threading",
        envs=["Threading_D0", "Threading_D0", "Threading_D0"],
        robots=["Sawyer", "IIWA", "UR5e"],
        grippers=["RethinkGripper", "Robotiq85Gripper", "Robotiq85Gripper"],
    ),
    dict(
        name="threading",
        envs=["Threading_D1", "Threading_D1", "Threading_D1"],
        robots=["Sawyer", "IIWA", "UR5e"],
        grippers=["RethinkGripper", "Robotiq85Gripper", "Robotiq85Gripper"],
    ),
]


def make_reset_video(
    env_meta,
    env_name,
    robot_name,
    camera_name,
    video_path,
    num_frames,
    gripper_name=None,
    height=512,
    width=512,
    fps=5,
    position_perturbation_size=0.01,
    rotation_perturbation_size=0.087,
    fovy_perturbation_size=5.0,
    seed=None,
):
    env = RobometerUtils.create_robometer_env(
        env_meta=env_meta,
        env_name=env_name,
        env_class=EnvRobometer,
        robot=robot_name,
        gripper=gripper_name,
        camera_names=[camera_name],
        camera_height=height,
        camera_width=width,
        render=False,
        render_offscreen=True,
        use_image_obs=True,
        use_depth_obs=True,
        use_pointmap_obs=True,
        randomize_camera_on_reset=True,
        position_perturbation_size=position_perturbation_size,
        rotation_perturbation_size=rotation_perturbation_size,
        fovy_perturbation_size=fovy_perturbation_size,
        random_state=np.random.RandomState(seed),
    )

    frames = []
    try:
        for _ in tqdm(range(num_frames), desc=env_name):
            observation = env.reset()
            rgb = observation[f"{camera_name}_image"].astype(np.uint8, copy=False)
            depth = np.asarray(observation[f"{camera_name}_depth"])
            if depth.ndim == 3:
                depth = depth[..., 0]
            pointmap = np.asarray(observation[f"{camera_name}_pointmap"])
            frames.append((rgb, depth, np.linalg.norm(pointmap, axis=-1)))
    finally:
        env.close()

    depth_range = VizUtils.percentile_range([depth for _, depth, _ in frames])
    pointmap_range = VizUtils.percentile_range([pointmap for _, _, pointmap in frames])

    video_writer = imageio.get_writer(video_path, fps=fps)
    try:
        for rgb, depth, pointmap in frames:
            depth_rgb = VizUtils.colorize_viridis(depth, depth_range)
            pointmap_rgb = VizUtils.colorize_viridis(pointmap, pointmap_range)
            video_writer.append_data(
                np.concatenate((rgb, depth_rgb, pointmap_rgb), axis=1)
            )
    finally:
        video_writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-folder", default=os.path.join(os.path.dirname(__file__), "../../datasets/source"))
    parser.add_argument("--output-folder", default=OUTPUT_FOLDER)
    parser.add_argument("--camera-name", default="agentview")
    parser.add_argument("--tasks", nargs="+", help="Only render the named task groups")
    parser.add_argument("--num-resets", type=int, default=NUM_RESETS)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--position-perturbation-size", type=float, default=0.01)
    parser.add_argument("--rotation-perturbation-size", type=float, default=0.087)
    parser.add_argument("--fovy-perturbation-size", type=float, default=5.0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output_folder = os.path.expandvars(os.path.expanduser(args.output_folder))
    dataset_folder = os.path.expandvars(os.path.expanduser(args.dataset_folder))
    os.makedirs(output_folder, exist_ok=True)

    for d in DATASET_INFOS:
        if args.tasks and d["name"] not in args.tasks:
            continue
        env_meta = get_env_metadata_from_dataset(
            dataset_path=os.path.join(dataset_folder, f"{d['name']}.hdf5")
        )
        robot_names = ["Panda"] * len(d["envs"])
        need_robot_ext = False
        if "robots" in d:
            robot_names = d["robots"]
            need_robot_ext = True
        gripper_names = [None] * len(d["envs"])
        if "grippers" in d:
            gripper_names = d["grippers"]

        for env_ind, env in enumerate(d["envs"]):
            suffix = "{}_{}.mp4".format(env, robot_names[env_ind]) if need_robot_ext else "{}.mp4".format(env)
            output_path = os.path.join(output_folder, suffix)
            print(suffix)
            make_reset_video(
                env_meta=env_meta,
                env_name=env,
                robot_name=robot_names[env_ind],
                gripper_name=gripper_names[env_ind],
                camera_name=args.camera_name,
                video_path=output_path,
                num_frames=args.num_resets,
                height=args.height,
                width=args.width,
                fps=args.fps,
                position_perturbation_size=args.position_perturbation_size,
                rotation_perturbation_size=args.rotation_perturbation_size,
                fovy_perturbation_size=args.fovy_perturbation_size,
                seed=args.seed,
            )
