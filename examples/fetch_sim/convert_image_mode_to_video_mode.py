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
# import pdb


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
    Convert existing image-mode dataset to video-mode format.

    Args:
      - dataset_file: Path to the existing image-mode dataset directory.
      - push_to_hub: Whether to push the converted dataset to Hugging Face Hub.
      - load_count: Number of trajectories to load, -1 means load all trajectories.
    """
    # 修改位置1: 改为加载现有的image mode数据集而不是原始h5文件
    dataset = LeRobotDataset(repo_id)
    episodes = dataset.episode_data_index
    
    if load_count == -1:
        load_count = len(episodes)

    print(f"Loading {load_count} episodes from existing image-mode dataset")

    # 修改位置2: 创建video mode的数据集
    video_dataset = LeRobotDataset.create(
        repo_id=repo_id+"_video",
        robot_type="fetch",
        fps=10,
        features={
            "video": {
                "dtype": "video",
                "shape": (None, 128, 128, 3),  # 修改为video格式，None表示可变长度
                "names": ["time", "height", "width", "channel"],
            },
            "wrist_video": {
                "dtype": "video",
                "shape": (None, 128, 128, 3),
                "names": ["time", "height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (None, 30),  # 修改为时间序列
                "names": ["time", "state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (None, 13),  # 修改为时间序列
                "names": ["time", "actions"],
            },
        },
        video_writer_threads=10,  # 修改为video writer
    )

    # Iterate through each episode
    for eps_id in range(load_count):
        eps_data = dataset[eps_id]
        eps_len = len(eps_data["image"])  # 获取episode长度
        
        print(f"Processing episode {eps_id} with {eps_len} frames")

        # 修改位置3: 收集整个episode的数据
        images = []
        wrist_images = []
        states = []
        actions = []
        
        for i in range(eps_len):
            images.append(eps_data["image"][i])
            wrist_images.append(eps_data["wrist_image"][i])
            states.append(eps_data["state"][i])
            actions.append(eps_data["actions"][i])
        
        # 转换为numpy数组
        images = np.stack(images)
        wrist_images = np.stack(wrist_images)
        states = np.stack(states)
        actions = np.stack(actions)

        # 修改位置4: 添加整个视频序列而不是单帧
        video_dataset.add_frame({
            "state": states,
            "actions": actions,
            "video": images,
            "wrist_video": wrist_images,
        }, is_sequence=True)  # 标记这是一个序列

        video_dataset.save_episode(task=dataset.episode_data_index[eps_id]["task"])

    # Consolidate dataset
    video_dataset.consolidate(run_compute_stats=True)

    # Optional: Push dataset to Hugging Face Hub
    if push_to_hub:
        video_dataset.push_to_hub(
            tags=["ManiSkill-HAB-video", "fetch-v1"],
            private=True,
            push_videos=True,  # 修改为True以推送视频
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)