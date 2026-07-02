"""Robust LeRobot-style dataset loader for small Anyverse subsets.

The first version intentionally keeps video decoding optional. Parquet state/action
fields are enough to run policy smoke tests, while image keys are discovered from
metadata and represented by zero images if video decoding is unavailable.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import normalize, read_video_frame, to_float_tensor, zero_image


IMAGE_HINTS = ("image", "rgb", "camera", "video")
STATE_HINTS = ("observation.state", "state", "robot_state", "proprio")
ACTION_HINTS = ("action", "actions")
LANG_HINTS = ("task", "language", "instruction", "prompt")


@dataclass
class EpisodeRecord:
    parquet_path: Path
    root: Path
    task: str
    episode_index: int | None = None
    chunk_index: int | None = None
    file_index: int | None = None


def find_dataset_roots(data_root: str | Path, max_roots: int | None = None) -> list[Path]:
    """Return directories that look like a LeRobot repo: meta/info.json + data/."""
    root = Path(data_root)
    roots = []
    if (root / "meta" / "info.json").exists() and (root / "data").exists():
        roots.append(root)
    else:
        # Anyverse data is usually task/version/meta/info.json. Prefer a
        # bounded breadth-first scan over an unbounded rglob on large mounts.
        candidates = list(root.glob("*/meta/info.json")) + list(root.glob("*/*/meta/info.json"))
        for info in candidates:
            repo = info.parent.parent
            if (repo / "data").exists() and repo not in roots:
                roots.append(repo)
                if max_roots and len(roots) >= max_roots:
                    break
        if not roots:
            for info in root.rglob("meta/info.json"):
                repo = info.parent.parent
                if (repo / "data").exists():
                    roots.append(repo)
                if max_roots and len(roots) >= max_roots:
                    break
    return sorted(roots)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_info(root: Path) -> dict[str, Any]:
    path = root / "meta" / "info.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def infer_keys(root: Path, sample_df: pd.DataFrame | None = None) -> dict[str, list[str] | str | None]:
    info = load_info(root)
    feature_keys = list((info.get("features") or {}).keys())
    parquet_keys = list(sample_df.columns) if sample_df is not None else []
    all_keys = list(dict.fromkeys(feature_keys + parquet_keys))

    image_keys = [k for k in all_keys if any(h in k.lower() for h in IMAGE_HINTS) and k not in parquet_keys]
    state_keys = [k for k in all_keys if any(h == k.lower() or h in k.lower() for h in STATE_HINTS)]
    action_keys = [k for k in all_keys if k.lower() in ACTION_HINTS or k.lower().endswith(".action")]
    language_keys = [
        k
        for k in all_keys
        if any(h in k.lower() for h in LANG_HINTS) and not k.lower().endswith("task_index") and k.lower() != "sub_task_index"
    ]
    return {
        "image_keys": image_keys,
        "state_key": state_keys[0] if state_keys else None,
        "action_key": action_keys[0] if action_keys else None,
        "language_key": language_keys[0] if language_keys else None,
    }


def task_map(root: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    tasks_jsonl = read_jsonl(root / "meta" / "tasks.jsonl")
    for row in tasks_jsonl:
        idx = row.get("task_index", row.get("index", row.get("id")))
        text = row.get("task", row.get("language_instruction", row.get("instruction")))
        if idx is not None and text is not None:
            out[int(idx)] = str(text)
    tasks_parquet = root / "meta" / "tasks.parquet"
    if tasks_parquet.exists():
        try:
            df = pd.read_parquet(tasks_parquet)
            # Some LeRobot exports store task text in the dataframe index and
            # only keep task_index as a column.
            if "task_index" in df.columns and df.index.dtype == "object":
                for idx_text, row in df.iterrows():
                    out[int(row["task_index"])] = str(idx_text)
            for _, row in df.iterrows():
                idx = row.get("task_index", row.get("index", row.get("id", 0)))
                text = row.get("task", row.get("language_instruction", row.get("instruction", "")))
                if text:
                    out[int(idx)] = str(text)
        except Exception:
            pass
    return out


def inspect_lerobot_root(data_root: str | Path, max_roots: int = 8, max_episodes: int = 32) -> dict[str, Any]:
    """Collect a lightweight schema report without decoding full video files."""
    roots = find_dataset_roots(data_root, max_roots=max_roots)
    report: dict[str, Any] = {
        "data_root": str(data_root),
        "dataset_roots": [str(r) for r in roots],
        "num_dataset_roots": len(roots),
        "datasets": [],
    }
    for root in roots:
        parquet_files = sorted((root / "data").rglob("*.parquet"))
        sample_files = parquet_files[:max_episodes]
        info = load_info(root)
        sample_df = pd.read_parquet(sample_files[0]) if sample_files else None
        keys = infer_keys(root, sample_df)
        lengths = []
        columns = {}
        for p in sample_files:
            df = pd.read_parquet(p)
            lengths.append(len(df))
            if not columns:
                for c in df.columns:
                    v = df[c].iloc[0] if len(df) else None
                    arr = np.asarray(v) if isinstance(v, (list, tuple, np.ndarray)) else None
                    columns[c] = {
                        "dtype": str(df[c].dtype),
                        "sample_type": type(v).__name__,
                        "shape": list(arr.shape) if arr is not None else [],
                    }
        videos = sorted((root / "videos").rglob("*.mp4"))[:5] if (root / "videos").exists() else []
        meta_files = sorted(str(p.relative_to(root)) for p in (root / "meta").glob("*")) if (root / "meta").exists() else []
        report["datasets"].append(
            {
                "root": str(root),
                "num_parquet": len(parquet_files),
                "episode_count_meta": info.get("total_episodes"),
                "fps": info.get("fps"),
                "robot_type": info.get("robot_type"),
                "observation_keys": [k for k in (info.get("features") or {}) if k.startswith("observation")],
                "image_keys": keys["image_keys"],
                "state_key": keys["state_key"],
                "action_key": keys["action_key"],
                "language_key": keys["language_key"],
                "columns": columns,
                "episode_length": {
                    "min": min(lengths) if lengths else 0,
                    "max": max(lengths) if lengths else 0,
                    "mean": float(np.mean(lengths)) if lengths else 0.0,
                    "sample": lengths[:10],
                },
                "meta_files": meta_files,
                "video_examples": [str(v.relative_to(root)) for v in videos],
                "has_videos_dir": (root / "videos").exists(),
            }
        )
    return report


def make_lerobot_subset(data_root: str | Path, out_root: str | Path, max_episodes: int = 16) -> list[Path]:
    """Copy a tiny LeRobot subset.

    Metadata and parquet files are copied. Video mp4 files are intentionally not
    copied in the default tutorial path because they can be large; the first
    loader version can smoke-test models with state/action and zero-image
    placeholders.
    """
    roots = find_dataset_roots(data_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    remaining = max_episodes
    for root in roots:
        if remaining <= 0:
            break
        rel = root.relative_to(Path(data_root)) if Path(data_root) in root.parents or root == Path(data_root) else Path(root.name)
        dst = out_root / rel
        if (root / "meta").exists():
            shutil.copytree(root / "meta", dst / "meta", dirs_exist_ok=True)
        parquet_files = sorted((root / "data").rglob("*.parquet"))[:remaining]
        for p in parquet_files:
            target = dst / p.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            copied.append(target)
        remaining -= len(parquet_files)
    return copied


class LeRobotAnyverseDataset(Dataset):
    """Small episode-window dataset for LeRobot-format state/action data.

    Output batch fields:
      image: [3, H, W]
      state: [state_dim]
      actions: [action_horizon, action_dim]
      next_state: [state_dim]
      text: language/task prompt
    """

    def __init__(
        self,
        data_root: str | Path,
        max_episodes: int | None = None,
        observation_horizon: int = 1,
        action_horizon: int = 20,
        image_size: int = 64,
        image_key: str | None = None,
        image_keys: list[str] | str | None = None,
        decode_video: bool = False,
        normalize_action: bool = True,
        normalize_state: bool = True,
        default_prompt: str = "Perform the manipulation task.",
        stats_cache: str | Path | None = None,
    ):
        self.data_root = Path(data_root)
        self.observation_horizon = observation_horizon
        self.action_horizon = action_horizon
        self.image_size = image_size
        self.requested_image_key = image_key
        self.requested_image_keys = image_keys
        self.decode_video = decode_video
        self.normalize_action = normalize_action
        self.normalize_state = normalize_state
        self.default_prompt = default_prompt
        self.records = self._discover_records(max_episodes)
        if not self.records:
            raise FileNotFoundError(f"No parquet episodes found under {self.data_root}")
        self._frames: list[tuple[int, int]] = []
        self._episode_cache: dict[int, pd.DataFrame] = {}
        self._video_path_cache: dict[tuple[int, str], Path | None] = {}
        self.keys = self._infer_keys_from_first()
        self.image_keys = self._select_image_keys()
        self.image_key = self.image_keys[0] if self.image_keys else None
        self.stats = self._load_or_compute_stats(stats_cache)
        self._build_index()

    def _discover_records(self, max_episodes: int | None) -> list[EpisodeRecord]:
        out: list[EpisodeRecord] = []
        roots = find_dataset_roots(self.data_root)
        for root in roots:
            tm = task_map(root)
            for p in sorted((root / "data").rglob("*.parquet")):
                task = self.default_prompt
                try:
                    df_head = pd.read_parquet(p, columns=["task_index"])
                    if len(df_head):
                        task = tm.get(int(df_head["task_index"].iloc[0]), task)
                except Exception:
                    if root.parent.name:
                        task = root.parent.name.replace("_", " ")
                out.append(EpisodeRecord(p, root, task, **self._parse_episode_ids(p, root)))
                if max_episodes and len(out) >= max_episodes:
                    return out
        return out

    def _parse_episode_ids(self, path: Path, root: Path) -> dict[str, int | None]:
        stem = path.stem
        parent = path.parent.name
        chunk_index = None
        if parent.startswith("chunk-"):
            try:
                chunk_index = int(parent.split("-")[-1])
            except ValueError:
                chunk_index = None
        episode_index = None
        file_index = None
        if stem.startswith("episode_"):
            episode_index = int(stem.split("_")[-1])
        elif stem.startswith("file_"):
            file_index = int(stem.split("_")[-1])
        return {"episode_index": episode_index, "chunk_index": chunk_index, "file_index": file_index}

    def _load_episode(self, episode_i: int) -> pd.DataFrame:
        if episode_i not in self._episode_cache:
            self._episode_cache[episode_i] = pd.read_parquet(self.records[episode_i].parquet_path)
            if len(self._episode_cache) > 8:
                self._episode_cache.pop(next(iter(self._episode_cache)))
        return self._episode_cache[episode_i]

    def _infer_keys_from_first(self) -> dict[str, Any]:
        df = self._load_episode(0)
        keys = infer_keys(self.records[0].root, df)
        if not keys["action_key"]:
            raise KeyError("Could not infer action key from dataset.")
        if not keys["state_key"]:
            keys["state_key"] = keys["action_key"]
        return keys

    def _match_image_key(self, requested: str, available: list[str]) -> str:
        for key in available:
            if requested == key or requested in key:
                return key
        return requested

    def _select_image_keys(self) -> list[str]:
        available = list(self.keys.get("image_keys") or [])
        requested = self.requested_image_keys
        if isinstance(requested, str):
            requested_items = [x.strip() for x in requested.split(",") if x.strip()]
        elif requested:
            requested_items = list(requested)
        elif self.requested_image_key:
            requested_items = [self.requested_image_key]
        else:
            requested_items = []
        if requested_items:
            if len(requested_items) == 1 and requested_items[0].lower() == "all":
                return available
            return [self._match_image_key(k, available) for k in requested_items]
        for key in available:
            if key.endswith(".head") or "head" in key:
                return [key]
        return available[:1]

    def _select_image_key(self) -> str | None:
        image_keys = list(self.keys.get("image_keys") or [])
        if self.requested_image_key:
            for key in image_keys:
                if self.requested_image_key == key or self.requested_image_key in key:
                    return key
            return self.requested_image_key
        for key in image_keys:
            if key.endswith(".head") or "head" in key:
                return key
        return image_keys[0] if image_keys else None

    def _build_index(self) -> None:
        for epi in range(len(self.records)):
            length = len(self._load_episode(epi))
            usable = max(1, length - self.action_horizon + 1)
            stride = max(1, self.action_horizon // 2)
            for t in range(0, usable, stride):
                self._frames.append((epi, t))

    def _load_or_compute_stats(self, stats_cache: str | Path | None) -> dict[str, torch.Tensor]:
        cache_path = Path(stats_cache) if stats_cache else self.data_root / "dataset_statistics.json"
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                return {k: torch.tensor(v, dtype=torch.float32) for k, v in raw.items()}
            except Exception:
                pass
        actions, states = [], []
        for epi in range(min(len(self.records), 32)):
            df = self._load_episode(epi)
            action_key = self.keys["action_key"]
            state_key = self.keys["state_key"]
            actions.append(np.stack(df[action_key].map(lambda x: np.asarray(x, dtype=np.float32)).to_list()))
            states.append(np.stack(df[state_key].map(lambda x: np.asarray(x, dtype=np.float32)).to_list()))
        a = torch.from_numpy(np.concatenate(actions, axis=0)).float()
        s = torch.from_numpy(np.concatenate(states, axis=0)).float()
        stats = {
            "action_mean": a.mean(0),
            "action_std": a.std(0).clamp_min(1e-6),
            "state_mean": s.mean(0),
            "state_std": s.std(0).clamp_min(1e-6),
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({k: v.tolist() for k, v in stats.items()}, indent=2), encoding="utf-8")
        except Exception:
            pass
        return stats

    def _resolve_video_path(self, episode_i: int, image_key: str | None) -> Path | None:
        if not image_key:
            return None
        cache_key = (episode_i, image_key)
        if cache_key in self._video_path_cache:
            return self._video_path_cache[cache_key]
        rec = self.records[episode_i]
        info = load_info(rec.root)
        chunks_size = int(info.get("chunks_size") or 1000)
        episode_index = rec.episode_index
        file_index = rec.file_index
        chunk_index = rec.chunk_index
        if episode_index is None:
            try:
                df = self._load_episode(episode_i)
                if "episode_index" in df.columns and len(df):
                    episode_index = int(df["episode_index"].iloc[0])
            except Exception:
                episode_index = None
        if chunk_index is None and episode_index is not None:
            chunk_index = episode_index // chunks_size
        values = {
            "video_key": image_key,
            "episode_index": episode_index or 0,
            "episode_chunk": chunk_index or 0,
            "chunk_index": chunk_index or 0,
            "file_index": file_index if file_index is not None else (episode_index or 0),
        }
        candidates: list[Path] = []
        template = info.get("video_path")
        if template:
            try:
                candidates.append(rec.root / template.format(**values))
            except Exception:
                pass
        if rec.episode_index is not None:
            candidates.extend((rec.root / "videos").glob(f"**/{image_key}/episode_{rec.episode_index:06d}.mp4"))
            candidates.extend((rec.root / "videos").glob(f"**/episode_{rec.episode_index:06d}.mp4"))
        if rec.file_index is not None:
            candidates.extend((rec.root / "videos").glob(f"**/{image_key}/file_{rec.file_index:03d}.mp4"))
            candidates.extend((rec.root / "videos").glob(f"**/file_{rec.file_index:03d}.mp4"))
        path = next((p for p in candidates if p.exists()), None)
        self._video_path_cache[cache_key] = path
        return path

    def _load_one_image(self, episode_i: int, frame_index: int, image_key: str | None) -> torch.Tensor:
        if not self.decode_video:
            return zero_image(self.image_size)
        video_path = self._resolve_video_path(episode_i, image_key)
        if video_path is None:
            return zero_image(self.image_size)
        try:
            return read_video_frame(video_path, frame_index, self.image_size)
        except Exception:
            return zero_image(self.image_size)

    def _load_image(self, episode_i: int, frame_index: int) -> torch.Tensor:
        keys = self.image_keys or [None]
        images = [self._load_one_image(episode_i, frame_index, key) for key in keys]
        if len(images) == 1:
            return images[0]
        return torch.stack(images, dim=0)

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        epi, t = self._frames[idx]
        df = self._load_episode(epi)
        action_key = self.keys["action_key"]
        state_key = self.keys["state_key"]
        actions = []
        for j in range(self.action_horizon):
            row = min(t + j, len(df) - 1)
            actions.append(to_float_tensor(df[action_key].iloc[row]))
        actions_t = torch.stack(actions, dim=0)
        state_t = to_float_tensor(df[state_key].iloc[t]).float()
        next_state_t = to_float_tensor(df[state_key].iloc[min(t + self.action_horizon, len(df) - 1)]).float()
        if self.normalize_action:
            actions_t = normalize(actions_t, self.stats["action_mean"], self.stats["action_std"])
        if self.normalize_state:
            state_t = normalize(state_t, self.stats["state_mean"], self.stats["state_std"])
            next_state_t = normalize(next_state_t, self.stats["state_mean"], self.stats["state_std"])
        text = self.records[epi].task or self.default_prompt
        lang_key = self.keys.get("language_key")
        if lang_key and lang_key in df.columns:
            value = df[lang_key].iloc[t]
            if isinstance(value, str) and value.strip():
                text = value
        return {
            "image": self._load_image(epi, int(df["frame_index"].iloc[t]) if "frame_index" in df.columns else t),
            "state": state_t,
            "actions": actions_t,
            "next_state": next_state_t,
            "text": text,
            "episode_path": str(self.records[epi].parquet_path),
            "frame_index": int(t),
        }

    @property
    def action_dim(self) -> int:
        return int(self.stats["action_mean"].numel())

    @property
    def state_dim(self) -> int:
        return int(self.stats["state_mean"].numel())
