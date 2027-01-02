# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import numpy as np
import PIL.Image

from mapanything.utils.cropping import crop_image_and_other_optional_info
from mapanything.utils.image import preprocess_inputs


def test_preprocess_inputs_with_intrinsics():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    intrinsics = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float32)

    view = preprocess_inputs([{"img": image, "intrinsics": intrinsics}])[0]

    assert view["img"].shape == (1, 3, 392, 518)


def test_crop_passes_python_ints_to_pillow(monkeypatch):
    boxes = []
    crop = PIL.Image.Image.crop
    monkeypatch.setattr(
        PIL.Image.Image, "crop", lambda self, box: boxes.append(box) or crop(self, box)
    )
    pixels = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    bbox = tuple(np.array([2, 1, 9, 7]))

    image, *_ = crop_image_and_other_optional_info(pixels, bbox)

    np.testing.assert_array_equal(np.asarray(image), pixels[1:7, 2:9])
    assert all(type(value) is int for value in boxes[0])
