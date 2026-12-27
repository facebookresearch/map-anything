# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mapanything.utils import colmap_export
from mapanything.utils.colmap import read_model
from mapanything.utils.geometry import depthmap_to_camera_frame


@pytest.mark.parametrize("skip_point2d", [False, True])
def test_colmap_export_uses_half_integer_pixel_centers(
    tmp_path, monkeypatch, skip_point2d
):
    pytest.importorskip("pycolmap")
    # Unproject a small image with an off-center, non-square-pixel camera.
    K = torch.tensor([[4.0, 0.0, 2.25], [0.0, 8.0, 1.5], [0.0, 0.0, 1.0]])
    original = K.clone()
    depth = torch.ones(3, 5)
    points, mask = depthmap_to_camera_frame(depth, K)
    # Move two projections to opposite sides of the image boundary. The
    # visible point is at OpenCV x=-0.25, the one at x=4.75 is outside.
    points[1, 0, 0] -= 0.25 / K[0, 0]
    points[1, -1, 0] += 0.75 / K[0, 0]
    prediction = {
        "pts3d": points[None],
        "depth_z": depth[None, ..., None],
        "mask": mask[None, ..., None],
        "img_no_norm": torch.zeros_like(points)[None],
        "intrinsics": K[None],
        "camera_poses": torch.eye(4)[None],
    }
    # Keep exactly one point per pixel without requiring Open3D.
    monkeypatch.setattr(
        colmap_export,
        "voxel_downsample_point_cloud",
        lambda points, colors, *_: (points, colors),
    )
    colmap_export.export_predictions_to_colmap(
        outputs=[prediction],
        processed_views=[{}],
        image_names=["grid.png"],
        output_dir=tmp_path,
        save_images=False,
        save_ply=False,
        skip_point2d=skip_point2d,
    )

    # Check the serialized coordinates. An export/import round trip alone can
    # hide two missing conversions at opposite ends of the pipeline.
    cameras, images, _ = read_model(tmp_path / "sparse", ext=".bin")
    torch.testing.assert_close(K, original)
    np.testing.assert_allclose(cameras[1].params, [4.0, 8.0, 2.75, 2.0])
    if skip_point2d:
        assert len(images[1].xys) == 0
    else:
        y, x = np.indices(depth.shape)
        expected = np.stack((x, y), axis=-1) + 0.5
        expected[1, 0, 0] = 0.25
        expected[1, -1, 0] = 5.25
        visible = expected[..., 0] < depth.shape[1]
        np.testing.assert_allclose(images[1].xys, expected[visible])
        np.testing.assert_array_equal(
            images[1].point3D_ids, np.flatnonzero(visible) + 1
        )


def test_colmap_import_uses_integer_pixel_centers(tmp_path, monkeypatch):
    # Read a native camera without passing it through our own exporter.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demo_inference_on_colmap_outputs import load_colmap_data

    images, sparse = tmp_path / "images", tmp_path / "sparse"
    images.mkdir()
    sparse.mkdir()
    Image.new("RGB", (5, 3)).save(images / "grid.png")
    (sparse / "cameras.txt").write_text("1 PINHOLE 5 3 4 8 2.75 2\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 grid.png\n\n")
    (sparse / "points3D.txt").write_text("")

    views, names = load_colmap_data(tmp_path, ext=".txt")

    assert names == ["grid.png"]
    expected = torch.tensor([[4.0, 0.0, 2.25], [0.0, 8.0, 1.5], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(views[0]["intrinsics"], expected)
