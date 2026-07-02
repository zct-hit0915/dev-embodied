from pathlib import Path

import numpy as np
import pandas as pd

from deve.data import LeRobotAnyverseDataset


def make_fake_lerobot(root: Path, episodes: int = 2):
    repo = root / "task_a" / "v1"
    (repo / "meta").mkdir(parents=True)
    (repo / "data" / "chunk-000").mkdir(parents=True)
    (repo / "meta" / "info.json").write_text(
        """
{
  "fps": 30,
  "total_episodes": 2,
  "features": {
    "action": {"dtype": "float32", "shape": [14]},
    "observation.state": {"dtype": "float32", "shape": [14]},
    "observation.images.head": {"dtype": "video", "shape": [480, 640, 3]}
  }
}
""".strip()
    )
    (repo / "meta" / "tasks.jsonl").write_text('{"task_index": 0, "task": "fold the cloth"}\n')
    for epi in range(episodes):
        rows = []
        for i in range(32):
            rows.append(
                {
                    "action": np.ones(14, dtype=np.float32) * i,
                    "observation.state": np.ones(14, dtype=np.float32) * (i + 1),
                    "frame_index": i,
                    "episode_index": epi,
                    "task_index": 0,
                }
            )
        pd.DataFrame(rows).to_parquet(repo / "data" / "chunk-000" / f"episode_{epi:06d}.parquet")
    return repo


def make_fake_multicam_lerobot(root: Path):
    repo = make_fake_lerobot(root, episodes=1)
    info = (repo / "meta" / "info.json").read_text()
    info = info.replace(
        '"observation.images.head": {"dtype": "video", "shape": [480, 640, 3]}',
        '"observation.images.head": {"dtype": "video", "shape": [480, 640, 3]},\n'
        '    "observation.images.left_wrist": {"dtype": "video", "shape": [480, 640, 3]},\n'
        '    "observation.images.right_wrist": {"dtype": "video", "shape": [480, 640, 3]}',
    )
    (repo / "meta" / "info.json").write_text(info)
    return repo


def test_dataset_shapes(tmp_path):
    make_fake_lerobot(tmp_path)
    ds = LeRobotAnyverseDataset(tmp_path, max_episodes=2, action_horizon=8, image_size=32)
    sample = ds[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["state"].shape == (14,)
    assert sample["actions"].shape == (8, 14)
    assert sample["text"] == "fold the cloth"


def test_video_fallback_keeps_shape(tmp_path):
    make_fake_lerobot(tmp_path)
    ds = LeRobotAnyverseDataset(tmp_path, max_episodes=1, action_horizon=4, image_size=24, decode_video=True, image_key="head")
    sample = ds[0]
    assert sample["image"].shape == (3, 24, 24)
    assert sample["image"].sum().item() == 0


def test_multiview_fallback_shape(tmp_path):
    make_fake_lerobot(tmp_path)
    ds = LeRobotAnyverseDataset(tmp_path, max_episodes=1, action_horizon=4, image_size=24, decode_video=True, image_keys="all")
    sample = ds[0]
    assert sample["image"].shape == (3, 24, 24)


def test_multiview_all_shape(tmp_path):
    make_fake_multicam_lerobot(tmp_path)
    ds = LeRobotAnyverseDataset(tmp_path, max_episodes=1, action_horizon=4, image_size=24, decode_video=True, image_keys="all")
    sample = ds[0]
    assert sample["image"].shape == (3, 3, 24, 24)
