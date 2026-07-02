# LeRobot Data

The loader searches for directories with:

- `meta/info.json`
- `data/**/*.parquet`
- optional `videos/**/*.mp4`

It infers:

- action key, usually `action`
- state key, usually `observation.state`
- image keys from `meta/info.json`
- task text from `meta/tasks.jsonl` or `meta/tasks.parquet`

Statistics are cached to `dataset_statistics.json` and used for state/action normalization. Missing language is replaced with a default prompt.

Video decoding is optional. Set `decode_video: true` in config or pass `--decode-video` to training/visualization scripts. The loader resolves both common templates:

- `videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4`
- `videos/{video_key}/chunk-{chunk_index:03d}/file_{file_index:03d}.mp4`

If a frame cannot be read, the dataset falls back to a zero image instead of crashing a smoke test.
