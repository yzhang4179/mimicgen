"""Pose utilities used to compute Robometer subtask distances."""

import numpy as np

import mimicgen.utils.pose_utils as PoseUtils


def se3_pose_distance(cur_pose, goal_pose):
    """Compute position plus rotation distance between SE(3) poses."""
    cur_pos, cur_rot = PoseUtils.unmake_pose(np.asarray(cur_pose))
    goal_pos, goal_rot = PoseUtils.unmake_pose(np.asarray(goal_pose))

    pos_dist = np.linalg.norm(goal_pos - cur_pos, axis=-1)

    delta_rot = np.matmul(goal_rot, np.swapaxes(cur_rot, -1, -2))
    arc_cos_in = (np.trace(delta_rot, axis1=-2, axis2=-1) - 1.) / 2.
    arc_cos_in = np.clip(arc_cos_in, -1., 1.)
    rot_dist = np.arccos(arc_cos_in)

    return pos_dist + rot_dist


def object_relative_pose(manipulated_pose, reference_pose):
    """Express a manipulated object pose in the reference object frame."""
    reference_pose_inv = PoseUtils.pose_inv(np.asarray(reference_pose))
    return PoseUtils.pose_in_A_to_pose_in_B(
        pose_in_A=np.asarray(manipulated_pose),
        pose_A_in_B=reference_pose_inv,
    )
