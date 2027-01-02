# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import pytest
import torch

from mapanything.utils.multiview_confidence import compute_multiview_depth_confidence

HEIGHT, WIDTH = 24, 32


def _scene(second_view_flipped):
    """Two views of a plane at depth 2, where view 1 disagrees on its left half."""
    depths = [torch.full((1, HEIGHT, WIDTH, 1), 2.0) for _ in range(2)]
    depths[1][:, :, : WIDTH // 2] = 3.0
    intrinsics = torch.tensor([[[30.0, 0, 15.5], [0, 30.0, 11.5], [0, 0, 1]]])
    poses = [torch.eye(4)[None] for _ in range(2)]
    if second_view_flipped:
        # Turn view 1 by 180 degrees around y, so that the frustums do not overlap
        poses[1] = torch.diag(torch.tensor([-1.0, 1, -1, 1]))[None]
    return {
        "depth_z": depths,
        "intrinsics": [intrinsics, intrinsics.clone()],
        "camera_poses": poses,
    }


def _batch(scenes):
    return {
        key: [torch.cat(views) for views in zip(*(scene[key] for scene in scenes))]
        for key in scenes[0]
    }


@pytest.mark.parametrize(
    "flipped", [(True, False), (False, True), (False, False), (True, True)]
)
def test_batched_confidence_matches_each_scene_on_its_own(flipped):
    scenes = [_scene(second_view_flipped=value) for value in flipped]

    batched = compute_multiview_depth_confidence(**_batch(scenes))

    for batch_idx, scene in enumerate(scenes):
        single = compute_multiview_depth_confidence(**scene)
        for view_idx in range(2):
            assert torch.equal(batched[view_idx][batch_idx], single[view_idx][0])


def test_confidence_values_for_overlapping_and_separate_views():
    overlapping = compute_multiview_depth_confidence(**_scene(False))
    for confidence in overlapping:
        assert torch.all(confidence[..., : WIDTH // 2] == 0)
        assert torch.all(confidence[..., WIDTH // 2 :] == 1)

    separate = compute_multiview_depth_confidence(**_scene(True))
    for confidence in separate:
        assert torch.all(confidence == 1)
