"""Simple tensor transforms for robot observations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def to_float_tensor(value) -> torch.Tensor:
    arr = np.asarray(value, dtype=np.float32).copy()
    return torch.from_numpy(arr)


def zero_image(size: int = 64) -> torch.Tensor:
    """Return a placeholder RGB image as [3, H, W]."""
    return torch.zeros(3, size, size, dtype=torch.float32)


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def resize_chw(image: torch.Tensor, size: int) -> torch.Tensor:
    """Resize a CHW float image to a square size."""
    if image.shape[-2:] == (size, size):
        return image
    return F.interpolate(image.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)


def read_video_frame(video_path, frame_index: int, image_size: int) -> torch.Tensor:
    """Read one RGB frame from an mp4 as [3, H, W] in [0, 1].

    OpenCV is used first because it supports random frame seeking and is present
    in the DSW image. Any failure is raised to the caller so the dataset can
    decide whether to fallback to a zero image.
    """
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(frame_index), 0))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        arr = np.asarray(frame, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    except Exception:
        import imageio.v3 as iio

        frame = iio.imread(video_path, index=max(int(frame_index), 0))
        arr = np.asarray(frame, dtype=np.float32)
        if arr.max() > 1:
            arr = arr / 255.0
        tensor = torch.from_numpy(arr[..., :3]).permute(2, 0, 1).contiguous()
        return resize_chw(tensor, image_size)
