import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LEROBOT_HOME, LeRobotDataset
import tyro
from pathlib import Path
import re
from typing import Union
import gzip
import json


def load_json(filename: Union[str, Path]):
    filename = str(filename)
    if filename.endswith(".gz"):
        f = gzip.open(filename, "rt")
    elif filename.endswith(".json"):
        f = open(filename, "rt")
    else:
        raise RuntimeError(f"Unsupported extension: {filename}")
    ret = json.loads(f.read())
    f.close()
    return ret


def load_h5_data(data):
    """
    Recursively load all HDF5 datasets into memory.
    """
    out = {}
    for k in data.keys():
        if isinstance(data[k], h5py.Dataset):
            out[k] = data[k][:]
        else:
            out[k] = load_h5_data(data[k])
    return out


def main(
    dataset_file: str,
    repo_id : str,
    task : str = "debug",
    push_to_hub: bool = False,
    load_count: int = -1,
):
    """
    Convert ManiSkill dataset to LeRobot format and save to a specified output path.

    Args:
      - dataset_file: Path to the ManiSkill dataset .h5 file.
      - push_to_hub: Whether to push the converted dataset to Hugging Face Hub.
      - load_count: Number of trajectories to load, -1 means load all trajectories.
    """
    # Open ManiSkill dataset h5 file and corresponding JSON file
    data = h5py.File(dataset_file, "r")

    json_file = dataset_file.replace(".h5", ".json")
    json_data = load_json(json_file)
    episodes = json_data["episodes"]

    if load_count == -1:
        load_count = len(episodes)

    print(f"Loading {load_count} episodes from {dataset_file}")

    # Create LeRobot dataset, defining features. Adjust shapes according to your actual data
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="fetch",
        fps=10,
        features={
            "observation.images.image": {
                "dtype": "video",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.wrist_image": {
                "dtype": "video",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (27,),
                "names": ["state"],
            },
            "action": {
                "dtype": "float32",
                "shape": (13,),
                "names": ["action"],
            },
        },
        use_videos=True
    )
    dataset.start_image_writer(num_processes=4, num_threads=4)

    # Iterate through each episode (trajectory)
    for eps_id in range(load_count):
        eps = episodes[eps_id]
        traj_key = f"traj_{eps['episode_id']}"
        if traj_key not in data:
            continue

        # Load trajectory data (convert to in-memory numpy arrays)
        trajectory = data[traj_key]
        trajectory = load_h5_data(trajectory)
        actions = np.array(trajectory["actions"], dtype=np.float32)
        eps_len = len(actions)
        print(f"Processing episode {eps_id} with {eps_len} frames")

        obs = trajectory["obs"]
        qpos = np.array(obs["agent"]["qpos"], dtype=np.float32)  # [T+1, 12]
        tcp_pose_wrt_base = np.array(obs["extra"]["tcp_pose_wrt_base"], dtype=np.float32)  # [T+1, 7]
        obj_pose_wrt_base = np.array(obs["extra"]["obj_pose_wrt_base"], dtype=np.float32)  # [T+1, 7]
        is_grasped_float = obs["extra"]["is_grasped"].astype(np.float32)[:, np.newaxis]  # (T+1, 1)
        state = np.hstack([qpos, tcp_pose_wrt_base, obj_pose_wrt_base, is_grasped_float])  # [T+1, 30]
        print(f"State shape: {state.shape}")

        images = obs["sensor_data"]["fetch_head_cam2"]["rgb"]  # img_dim: (T+1, 256, 256, 3)
        print(f"Image shape: {images.shape}")
        wrist_images = obs["sensor_data"]["fetch_hand_cam2"]["rgb"]
        print(f"Wrist image shape: {wrist_images.shape}")

        # Iterate through each frame in the trajectory
        for i in range(eps_len):
            tmp_image = images[i]
            tmp_wrist_image = wrist_images[i]
            tmp_state = state[i]
            tmp_action = actions[i]

            # Add current frame data to LeRobot dataset
            dataset.add_frame({
                "observation.state": tmp_state,
                "action": tmp_action,
                "observation.images.image": tmp_image,
                "observation.images.wrist_image": tmp_wrist_image,
            })

        dataset.save_episode(task=task, encode_videos=True)

    # Consolidate dataset (merge all frames and generate index, statistics can be computed later)
    dataset.consolidate(run_compute_stats=True)

    # Optional: Push dataset to Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["ManiSkill-HAB", "fetch-v3"],
            private=True,
            push_videos=False,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)