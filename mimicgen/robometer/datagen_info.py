"""Compute and store Robometer task progress."""
import numpy as np

from mimicgen.datagen.datagen_info import DatagenInfo


def compute_episode_progress(subtask_distances, blocked_subtasks):
    """
    Convert per-subtask distance trajectories into global task progress.

    Args:
        subtask_distances (list): list of 1D distance arrays, one per subtask
        blocked_subtasks (list): one boolean per subtask. A subtask is blocked
            when an earlier subtask failed, so its full interval stays at zero.

    Returns:
        results (dict): per-timestep progress, pose distance, and subtask index
    """
    subtask_distances = [np.asarray(x, dtype=np.float64).reshape(-1) for x in subtask_distances]
    blocked_subtasks = np.asarray(blocked_subtasks, dtype=bool).reshape(-1)
    assert len(blocked_subtasks) == len(subtask_distances)
    lengths = np.array([len(x) for x in subtask_distances], dtype=np.int64)
    assert lengths.sum() > 0, "timestep count must be positive"
    subtask_boundaries = np.concatenate(([0.], np.cumsum(lengths) / float(lengths.sum())))

    progress = []
    subtask_index = []
    for i, distances in enumerate(subtask_distances):
        
        start_distance = distances[0]
        if np.isclose(start_distance, 0.):
            local_progress = np.isclose(distances, 0.).astype(np.float64)
        else:
            local_progress = np.clip(1. - distances / start_distance, 0., 1.)

        low, high = subtask_boundaries[i:i + 2]
        subtask_progress = low + (high - low) * local_progress
        if blocked_subtasks[i]:
            subtask_progress[:] = 0.
        progress.append(subtask_progress)
        subtask_index.append(np.full(len(distances), i, dtype=np.int64))

    progress = np.concatenate(progress)
    pose_distance = np.concatenate(subtask_distances)
    subtask_index = np.concatenate(subtask_index)

    return dict(progress=progress, pose_distance=pose_distance, subtask_index=subtask_index)


class RobometerDatagenInfo(DatagenInfo):
    """DatagenInfo with scalar Robometer progress fields."""

    def __init__(
        self,
        datagen_info,
        robometer_progress,
        robometer_pose_distance,
        robometer_subtask_index,
    ):
        """
        Args:
            datagen_info (DatagenInfo): original per-timestep data generation info
            robometer_progress (float): global progress in [0, 1]
            robometer_pose_distance (float): active subtask SE(3) distance
            robometer_subtask_index (int): active subtask index
        """
        datagen_info = datagen_info.to_dict()
        super(RobometerDatagenInfo, self).__init__(
            eef_pose=datagen_info.get("eef_pose", None),
            object_poses=datagen_info.get("object_poses", None),
            subtask_term_signals=datagen_info.get("subtask_term_signals", None),
            target_pose=datagen_info.get("target_pose", None),
            gripper_action=datagen_info.get("gripper_action", None),
        )
        self.robometer_progress = float(robometer_progress)
        self.robometer_pose_distance = float(robometer_pose_distance)
        self.robometer_subtask_index = int(robometer_subtask_index)

    def to_dict(self):
        """Convert this instance to a dictionary containing the same information."""
        ret = super(RobometerDatagenInfo, self).to_dict()
        ret["robometer_progress"] = self.robometer_progress
        ret["robometer_pose_distance"] = self.robometer_pose_distance
        ret["robometer_subtask_index"] = self.robometer_subtask_index
        return ret
