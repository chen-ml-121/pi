"""Compute exact state and relative-action stats for UMI 8.24_processed."""

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet

from openpi.shared import normalize
from openpi.training import config as config_lib


CONFIG_NAME = "pi05_franka_dual_umi_processed_relative_lora"
JOINT_SLICES = (slice(0, 7), slice(8, 15))


def main() -> None:
    config = config_lib.get_config(CONFIG_NAME)
    data_config = config.data.create(config.assets_dirs, config.model)
    root = Path(os.environ.get("HF_LEROBOT_HOME", ".")) / data_config.repo_id
    session_roots = sorted(path.parent.parent for path in root.glob("*/meta/info.json"))
    if not session_roots:
        raise FileNotFoundError(f"No UMI session datasets under {root}")

    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    total_frames = 0
    total_episodes = 0
    horizon = config.model.action_horizon
    for session_root in session_roots:
        files = sorted((session_root / "data").glob("chunk-*/file-*.parquet"))
        table = pa.concat_tables([parquet.read_table(path) for path in files]).to_pydict()
        state = np.asarray(table["observation.state"], dtype=np.float32)
        action = np.asarray(table["action"], dtype=np.float32)
        episode = np.asarray(table["episode_index"], dtype=np.int64)
        if state.shape[1] != 16 or action.shape[1] != 16:
            raise ValueError(f"Expected 16D state/action, got {state.shape} and {action.shape}")
        starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
        ends = np.r_[starts[1:], len(episode)]
        stats["state"].update(state)
        for start, end in zip(starts, ends, strict=True):
            for batch_start in range(int(start), int(end), 1024):
                rows = np.arange(batch_start, min(batch_start + 1024, int(end)))
                query = np.minimum(rows[:, None] + np.arange(horizon), int(end) - 1)
                relative = action[query].copy()
                for joint_slice in JOINT_SLICES:
                    relative[..., joint_slice] -= state[rows, None, joint_slice]
                stats["actions"].update(relative)
        total_frames += len(state)
        total_episodes += len(starts)

    output_path = config.assets_dirs / data_config.repo_id
    normalize.save(output_path, {key: value.get_statistics() for key, value in stats.items()})
    print(f"sessions={len(session_roots)} episodes={total_episodes} frames={total_frames}")
    print(f"action_horizon={horizon}; relative joints=0:7,8:15; absolute grippers=7,15")
    print(f"wrote {output_path / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
