import shutil
import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LEROBOT_HOME, LeRobotDataset
import tyro
from pathlib import Path
import re
from mani_skill.utils import sapien_utils
from mani_skill.utils import common
from mani_skill.utils.io_utils import load_json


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
    path_obj = Path(dataset_file)
    task_name = path_obj.parent.parent.name  # e.g., "set_table"
    action_name = path_obj.parent.name  # e.g., "pick"
    file_stem = path_obj.stem  # e.g., "013_apple"
    obj_name = re.sub(r"^\d+_", "", file_stem)  # e.g., "apple"
    task_desc = f"{action_name}_{obj_name}"  # e.g., "set_table: pick_apple"

    json_file = dataset_file.replace(".h5", ".json")
    json_data = load_json(json_file)
    episodes = json_data["episodes"]

    if load_count == -1:
        load_count = len(episodes)

    print(f"Loading {load_count} episodes from {dataset_file}")

    # Create LeRobot dataset, defining features. Adjust shapes according to your actual data
    dataset = LeRobotDataset.create(
        repo_id=repo_id+"/"+f"{action_name}_{obj_name}",
        robot_type="fetch",
        fps=10,
        features={
            "image": {
                "dtype": "image",
                "shape": (128, 128, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (128, 128, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (13,),  # Adjust dimension according to actual state vector
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (13,),  # Adjust dimension according to actual action vector
                "names": ["actions"],
            },
            "state_v": {
                "dtype": "float32",
                "shape": (12,),  # Adjust dimension according to actual state vector
                "names": ["state_v"],
            }
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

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
        qposs = np.array(obs["agent"]["qpos"], dtype=np.float32)  # [T+1, 12]
        qvels = np.array(obs["agent"]["qvel"], dtype=np.float32)  # [T+1, 12]
        gripper = np.array(obs["extra"]["is_grasped"], dtype=np.float32)  # [T+1]
        gripper = gripper.reshape(-1, 1)
        states = np.concatenate((qposs, gripper), axis=1)

        images = obs["sensor_data"]["fetch_head"]["rgb"]  # img_dim: (T+1, 128, 128, 3)
        wrist_images = obs["sensor_data"]["fetch_hand"]["rgb"]

        # Iterate through each frame in the trajectory
        for i in range(eps_len):
            tmp_image = images[i] if "fetch_head" in obs["sensor_data"] else np.zeros((128, 128, 3), dtype=np.uint8)
            tmp_wrist_image = wrist_images[i] if "fetch_hand" in obs["sensor_data"] else np.zeros((128, 128, 3), dtype=np.uint8)
            tmp_state = states[i] if "agent" in obs else np.zeros(13, dtype=np.float32)
            tmp_state_v = qvels[i] if "agent" in obs else np.zeros(12, dtype=np.float32)
            tmp_action = actions[i]

            if tmp_action.shape != (13,):
                raise ValueError(f"Expected actions shape (13,), got {tmp_action.shape}")

            # Add current frame data to LeRobot dataset
            dataset.add_frame({
                "image": tmp_image,
                "wrist_image": tmp_wrist_image,
                "state": tmp_state,
                "actions": tmp_action,
                "state_v": tmp_state_v
            })

        dataset.save_episode(task=task_desc)

    # Consolidate dataset (merge all frames and generate index, statistics can be computed later)
    dataset.consolidate(run_compute_stats=False)

    # Optional: Push dataset to Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["maniskill", "panda"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)