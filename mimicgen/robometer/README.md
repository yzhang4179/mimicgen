# Robometer

Robometer extends MimicGen without changing its original data-generation path. It adds camera randomization, RGB/depth/point-map observations, object-centric progress, and annotated playback videos.

## Structure

```text
mimicgen/robometer/
├── data_generator.py        # MimicGen generator with Robometer progress
├── datagen_info.py          # progress calculation and saved DatagenInfo fields
├── robosuite.py             # RGB, depth, point-map, and randomized-camera wrapper
└── utils/
    ├── config_utils.py      # Robometer observation and camera config settings
    ├── pose_utils.py        # SE(3) and object-relative pose distances
    ├── robomimic_utils.py   # EnvRobometer factory
    └── viz_utils.py         # RGB playback, progress plots, and reset colormaps

mimicgen/robometer_scripts/
├── generate_core_configs.py
├── generate_dataset.py
├── get_reset_videos.py
└── prepare_src_dataset.py
```

`RobometerDataGenerator` inherits the original `DataGenerator` and mirrors its generation flow. When the previous terminal signal contains `grasp`, the previous `object_ref` is treated as the held object and the current `object_ref` as its receptacle. Tasks without both references fall back to end-effector distance.

Each subtask receives an episode-duration-weighted interval. A named terminal signal is complete if it is true at any executed timestep; the final subtask uses MimicGen's task-success result. If an earlier subtask did not complete, the entire progress interval of every later subtask is zero.

Generated demonstrations add these aligned datasets under `datagen_info/`:

- `robometer_progress`: scalar progress in `[0, 1]`
- `robometer_pose_distance`: active SE(3) distance
- `robometer_subtask_index`: zero-based subtask index

Annotated playback writes every frame at 20 FPS by default. The robot view is on the left and the `1024 x 512` progress plot is on the right. Terminal signals are displayed top-to-bottom in the order defined by `mimicgen/env_interfaces/robosuite.py`.

## Observation configuration

Robometer configs extend `obs` without modifying the original MimicGen schema:

```json
{
  "obs": {
    "use_depth_obs": true,
    "use_pointmap_obs": true,
    "camera_randomization": {
      "randomize_on_reset": true,
      "position_perturbation_size": 0.01,
      "rotation_perturbation_size": 0.087,
      "fovy_perturbation_size": 5.0
    }
  }
}
```

Old configs remain valid: the extra modalities and reset randomization default to disabled in the custom generator.

## Commands

Run these from the MimicGen repository root:

```bash
# Add MimicGen metadata to a source dataset.
python mimicgen/robometer_scripts/prepare_src_dataset.py \
    --dataset datasets/source/square.hdf5 \
    --env_interface MG_Square \
    --env_interface_type robosuite

# Generate isolated configs under configs/robometer_core_configs.
python -m mimicgen.robometer_scripts.generate_core_configs

# Generate a dataset with RGB, depth, point maps, progress, and playback videos.
python mimicgen/robometer_scripts/generate_dataset.py \
    --config configs/robometer_core_configs/demo_src_square_task_D1.json

# Visualize randomized reset RGB, depth, and point maps.
python mimicgen/robometer_scripts/get_reset_videos.py \
    --dataset-folder datasets/source \
    --output-folder mimicgen_reset_vids \
    --tasks square
```
