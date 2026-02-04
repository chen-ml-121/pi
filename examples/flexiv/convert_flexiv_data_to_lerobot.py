import dataclasses
from pathlib import Path
from typing import Literal

import fnmatch
import os
import h5py
import numpy as np
import torch
import tqdm
import tyro

from lerobot.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def get_cameras(hdf5_files: list[Path]) -> list[str]:
    """从第一个 HDF5 文件中自动发现相机 key（以 'cam' 开头）。"""
    if not hdf5_files:
        return []
    with h5py.File(hdf5_files[0], "r") as ep:
        return [key for key in ep.keys() if key.startswith("cam")]


def has_effort(hdf5_files: list[Path]) -> bool:
    if not hdf5_files:
        return False
    with h5py.File(hdf5_files[0], "r") as ep:
        return (
            "left" in ep and "f_ext_tcp_frame" in ep["left"]
            and "right" in ep and "f_ext_tcp_frame" in ep["right"]
        )


def create_empty_dataset(
    repo_id: str,
    hdf5_files: list[Path],
    robot_type: str = "flexiv_rizon",
    mode: Literal["video", "image"] = "video",
    *,
    has_effort_flag: bool = True,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    motors = [
        # left arm
        "left_tcp_x", "left_tcp_y", "left_tcp_z",
        "left_tcp_quat_w", "left_tcp_quat_x", "left_tcp_quat_y", "left_tcp_quat_z",
        "left_gripper_width",
        # right arm
        "right_tcp_x", "right_tcp_y", "right_tcp_z",
        "right_tcp_quat_w", "right_tcp_quat_x", "right_tcp_quat_y", "right_tcp_quat_z",
        "right_gripper_width",
    ]

    cameras = get_cameras(hdf5_files)

    features: dict[str, dict] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),  # 16
            "names": motors,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),  # 16
            "names": motors,
        },
    }

    if has_effort_flag:
        # 左右手各 6 维，共 12 维
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (12,),
            "names": [
                "left_fx", "left_fy", "left_fz", "left_tx", "left_ty", "left_tz",
                "right_fx", "right_fy", "right_fz", "right_tx", "right_ty", "right_tz",
            ],
        }

    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),  # C, H, W
            "names": ["channels", "height", "width"],
        }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,  # Flexiv 记录脚本中指定的频率
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )
    return dataset


def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str, np.ndarray]:
    """
    从 HDF5 episode 中读取每个相机的图像，并转为 (N, C, H, W)，BGR→RGB。
    """
    imgs_per_cam: dict[str, np.ndarray] = {}
    for camera in cameras:
        if camera not in ep:
            print(f"Warning: Camera {camera} not found in HDF5 file")
            continue

        imgs_array = ep[camera][:]  # (N, H, W, C)
        # BGR → RGB（Flexiv 常用 OpenCV 存图）
        if imgs_array.shape[-1] == 3:
            imgs_array = imgs_array[..., [2, 1, 0]]

        # 确保是 uint8 且在 [0, 255]
        if imgs_array.dtype != np.uint8:
            max_val = imgs_array.max()
            if max_val <= 1.0:
                imgs_array = (imgs_array * 255).astype(np.uint8)
            else:
                imgs_array = imgs_array.astype(np.uint8)

        # HWC → CHW
        imgs_array = np.transpose(imgs_array, (0, 3, 1, 2))  # (N, C, H, W)
        imgs_per_cam[camera] = imgs_array

    return imgs_per_cam


def load_raw_episode_data(
    ep_path: Path,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor | None]:
    with h5py.File(ep_path, "r") as ep:
        # ====== 相机数据 ======
        imgs_per_cam = load_raw_images_per_camera(
            ep, [key for key in ep.keys() if key.startswith("cam")]
        )

        # ====== 基本检查 ======
        for arm in ["left", "right"]:
            if arm not in ep:
                raise KeyError(
                    f"Arm group '{arm}' not found in file {ep_path}. "
                    f"Available groups: {list(ep.keys())}"
                )

        left = ep["left"]
        right = ep["right"]

        required_keys = ["tcp_pose", "gripper_width", "action"]
        missing_left = [k for k in required_keys if k not in left]
        missing_right = [k for k in required_keys if k not in right]
        if missing_left:
            raise KeyError(f"Missing datasets in /left group: {missing_left}")
        if missing_right:
            raise KeyError(f"Missing datasets in /right group: {missing_right}")

        # ====== 读取左右 state ======
        tcp_left = left["tcp_pose"][:]         # (N, 7)
        grip_left = left["gripper_width"][:]   # (N,)
        tcp_right = right["tcp_pose"][:]       # (N, 7)
        grip_right = right["gripper_width"][:] # (N,)

        # 检查时间长度一致
        n_left = tcp_left.shape[0]
        n_right = tcp_right.shape[0]
        if n_left != n_right:
            raise ValueError(
                f"Left and right arm frame counts mismatch in {ep_path}: "
                f"left={n_left}, right={n_right}"
            )

        # state: [left_pose(7), left_grip(1), right_pose(7), right_grip(1)]
        state_np = np.hstack([
            tcp_left[:, :3],           # left x,y,z
            tcp_left[:, 3:],           # left qw,qx,qy,qz
            grip_left[:, None],        # left gripper
            tcp_right[:, :3],          # right x,y,z
            tcp_right[:, 3:],          # right qw,qx,qy,qz
            grip_right[:, None],       # right gripper
        ])  # (N, 16)

        # ====== 读取左右 action，并在特征维度拼接 ======
        action_left = left["action"][:]        # (N, 8)
        action_right = right["action"][:]      # (N, 8)

        if action_left.shape[0] != n_left or action_right.shape[0] != n_left:
            raise ValueError(
                f"Action length mismatch with tcp_pose in {ep_path}: "
                f"tcp_left={n_left}, act_left={action_left.shape[0]}, act_right={action_right.shape[0]}"
            )

        action_np = np.hstack([action_left, action_right])  # (N, 16)

        # ====== 力/力矩：左右拼成 12 维（如果都存在） ======
        effort = None
        if "f_ext_tcp_frame" in left and "f_ext_tcp_frame" in right:
            effort_left = left["f_ext_tcp_frame"][:]    # (N, 6)
            effort_right = right["f_ext_tcp_frame"][:]  # (N, 6)

            if effort_left.shape[0] != n_left or effort_right.shape[0] != n_left:
                raise ValueError(
                    f"Effort length mismatch with tcp_pose in {ep_path}: "
                    f"tcp_left={n_left}, eff_left={effort_left.shape[0]}, eff_right={effort_right.shape[0]}"
                )

            effort_np = np.hstack([effort_left, effort_right])  # (N, 12)
            effort = torch.from_numpy(effort_np).float()

        state = torch.from_numpy(state_np).float()
        action = torch.from_numpy(action_np).float()

    return imgs_per_cam, state, action, effort


def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    task: str,
    episodes: list[int] | None = None,
) -> tuple[LeRobotDataset, list[tuple[Path, str]]]:
    bad_episodes: list[tuple[Path, str]] = []

    if episodes is None:
        episodes = range(len(hdf5_files))

    for ep_idx in tqdm.tqdm(episodes):
        ep_path = hdf5_files[ep_idx]
        print(f"Processing HDF5 file: {ep_path}")
        try:
            imgs_per_cam, state, action, effort = load_raw_episode_data(ep_path)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"[SKIP] {ep_path} -> {err}")
            bad_episodes.append((ep_path, err))
            continue

        with h5py.File(ep_path, "r") as ep:
            instruction = ep.attrs.get("instruction", task)
        parts = instruction.split("_")
        instruction = " ".join(filter(None, parts)).capitalize().rstrip(".") + "."

        num_frames = state.shape[0]

        for i in range(num_frames):
            frame = {
                "observation.state": state[i],
                "action": action[i],
            }

            for camera, img_array in imgs_per_cam.items():
                frame[f"observation.images.{camera}"] = img_array[i]

            if effort is not None:
                frame["observation.effort"] = effort[i]

            dataset.add_frame(frame, task=instruction)

        dataset.save_episode()

    return dataset, bad_episodes


def port_flexiv_to_lerobot(
    raw_dir: Path,
    repo_id: str,
    task: str = "DEBUG",
    *,
    episodes: list[int] | None = None,
    push_to_hub: bool = False,
    mode: Literal["video", "image"] = "video",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory {raw_dir} does not exist.")

    # 收集所有 .h5 文件
    hdf5_files: list[Path] = []
    for root, _, files in os.walk(raw_dir):
        for filename in fnmatch.filter(files, "*.h5"):
            file_path = os.path.join(root, filename)
            hdf5_files.append(Path(file_path))

    if not hdf5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    dataset = create_empty_dataset(
        repo_id,
        hdf5_files,
        robot_type="Flexiv_Rizon_4S",
        mode=mode,
        has_effort_flag=has_effort(hdf5_files),
        dataset_config=dataset_config,
    )
    dataset, bad_episodes = populate_dataset(
        dataset,
        hdf5_files,
        task=task,
        episodes=episodes,
    )

    if push_to_hub:
        dataset.push_to_hub()

    if bad_episodes:
        print("\n===== Skipped episodes (errors) =====")
        for p, err in bad_episodes:
            print(f"- {p}\n  {err}")
        print(f"Total skipped: {len(bad_episodes)} / {len(hdf5_files)}")
    else:
        print("\nNo episodes skipped.")


if __name__ == "__main__":
    tyro.cli(port_flexiv_to_lerobot)