import argparse
import json
import logging
import os
import gc
import shutil
from concurrent.futures import ALL_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import torchvision
import cv2
import h5py
import numpy as np
import pickle
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm
import logging
import pdb
import os
import imageio # imageio-ffmpeg
from lerobot.common.datasets.compute_stats import auto_downsample_height_width, get_feature_stats, sample_indices
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import check_timestamps_sync, get_episode_data_index, validate_episode_buffer
import time

# Dataset feature definitions - Adapted for Franka robot HDF5 data
FEATURES = {
    # Image features
    "images.rgb.head": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "images.rgb.hand_left": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    # Comprehensive observation state (8-dim: 7 joints + 1 gripper)
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["left_joint_0", "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4", "left_joint_5","left_joint_6","gripper_width"],
    },
    # Action (same dimension as observation state)
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["left_joint_0", "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4", "left_joint_5","left_joint_6","gripper_width"],
    },
}

def filter_forbidden_frames(state_dict, position_threshold=0.001):
    """Filter forbidden frames based on position change threshold"""
    # state_dict shape: (n, 8)
    n_frames = len(state_dict)
    valid_mask = np.ones(n_frames, dtype=bool)
    
    if n_frames > 1:
        # Calculate inter-frame differences (excluding gripper)
        diff_sum = np.sum(np.abs(np.diff(state_dict[:, :7], axis=0)), axis=1)
        
        for i in range(n_frames - 1):
            if np.any(np.abs(diff_sum[i]) > position_threshold):
                valid_mask[i] = True  # Has motion, valid frame
            else:
                valid_mask[i] = False  # Static, likely forbidden frame
    
    return valid_mask


def filter_abnormal_timestamps(time_since_start, max_interval=0.2):
    """
    Filter frames with abnormal timestamp jumps
    max_interval: Maximum allowed inter-frame interval (seconds), beyond which is considered abnormal
    """
    n_frames = len(time_since_start)
    valid_mask = np.ones(n_frames, dtype=bool)
    if n_frames <= 1:
        return valid_mask
    
    # Calculate inter-frame time intervals
    time_diffs = np.diff(time_since_start)
    # Mark frames following intervals exceeding max_interval as abnormal (to be removed)
    abnormal_indices = np.where(time_diffs > max_interval)[0] + 1  # +1 corresponds to the following frame
    valid_mask[abnormal_indices] = False
    logging.info(f"Timestamp anomaly filtering: Original frames {len(time_since_start)}, after filtering {np.sum(valid_mask)} frames (removed {len(abnormal_indices)} abnormal frames)")
    return valid_mask


class FrankaDataset(LeRobotDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 0.1,  # Fix 1: Increase time tolerance to 0.1 seconds (covering normal frame rate fluctuations)
        download_videos: bool = True,
        local_files_only: bool = False,
        video_backend: str | None = None,
    ):
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            download_videos=download_videos,
            local_files_only=local_files_only,
            video_backend=video_backend,
        )

    def save_episode(self, episode_data: dict | None = None, videos: dict | None = None) -> None:
        if not episode_data:
            episode_buffer = self.episode_buffer

        validate_episode_buffer(episode_buffer, self.meta.total_episodes, self.features)
        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(set(tasks))
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(self.meta.total_frames, self.meta.total_frames + episode_length)
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)

        for task in episode_tasks:
            task_index = self.meta.get_task_index(task)
            if task_index is None:
                self.meta.add_task(task)

        episode_buffer["task_index"] = np.array([self.meta.get_task_index(task) for task in tasks])
        for key, ft in self.features.items():
            if key in ["index", "episode_index", "task_index"] or ft["dtype"] in ["video"]:
                continue
            episode_buffer[key] = np.stack(episode_buffer[key]).squeeze()
        for key in self.meta.video_keys:
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            episode_buffer[key] = str(video_path)  # PosixPath -> str
            video_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(videos[key], video_path)
        ep_stats = compute_episode_stats(episode_buffer, self.features)
        self._save_episode_table(episode_buffer, episode_index)
        self.meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats)
        ep_data_index = get_episode_data_index(self.meta.episodes, [episode_index])
        ep_data_index_np = {k: t.numpy() for k, t in ep_data_index.items()}
        check_timestamps_sync(
            episode_buffer["timestamp"],
            episode_buffer["episode_index"],
            ep_data_index_np,
            self.fps,
            self.tolerance_s,
        )
        if not episode_data:
            self.episode_buffer = self.create_episode_buffer()

    def add_frame(self, frame: dict) -> None:
        for name in frame:
            if isinstance(frame[name], np.ndarray) and frame[name].ndim == 0:
                frame[name] = frame[name].item()
            elif isinstance(frame[name], np.ndarray):
                frame[name] = frame[name].copy()
        
        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()
            
        frame_index = self.episode_buffer["size"]
        # Fix 2: Prioritize using local index of selected frame to generate continuous timestamps (avoid original timestamp confusion)
        if "local_frame_idx" in frame:
            timestamp = frame.pop("local_frame_idx") / self.fps
        else:
            timestamp = frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)

        for key in frame:
            if key == "task":
                self.episode_buffer["task"].append(frame["task"])
                continue
            if key not in self.features:
                raise ValueError(f"Frame element not in feature definition: '{key}' not in '{self.features.keys()}'.")
            self.episode_buffer[key].append(frame[key])
            
        self.episode_buffer["size"] += 1


def load_hdf5_data(episode_path: Path, save_path: Path, fps_factor: int, target_fps: int) -> Optional[Dict]:
    """Load data from HDF5 file and convert to LeRobot format (added timestamp anomaly filtering)"""
    def extract_images(hdf5_file, camera_key):
        """Extract image sequences from HDF5"""
        images = hdf5_file[camera_key][:]  # Shape: (N, 480, 640, 3)
        # If images are in BGR format, convert to RGB
        if images.shape[-1] == 3:
            images = np.array([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images])
        return images

    try:
        # Open HDF5 file
        with h5py.File(episode_path, "r") as hf:
            # Read core data
            current_pose_quat = hf["current_pose_quat"][:]  # (N,7)
            current_gripper_width = hf["current_gripper_width"][:]  # (N,)
            camera1_imgs = extract_images(hf, "camera_1_image")  # (N,480,640,3)
            camera3_imgs = extract_images(hf, "camera_3_image")  # (N,480,640,3)
            
            # Try to get timestamps
            try:
                time_since_start = hf["time_since_skill_started"][:]
            except KeyError:
                time_since_start = None

            # Validate data length consistency
            N = len(current_pose_quat)
            if len(current_gripper_width) != N:
                logging.warning(f"Gripper data length mismatch: {len(current_gripper_width)} vs {N}")
                return None
            if camera1_imgs.shape[0] != N:
                logging.warning(f"Camera1 image count mismatch: {camera1_imgs.shape[0]} vs {N}")
                return None
            if camera3_imgs.shape[0] != N:
                logging.warning(f"Camera3 image count mismatch: {camera3_imgs.shape[0]} vs {N}")
                return None

            # Build state dictionary
            state_dict = {}
            state_dict["observation.state"] = np.concatenate(
                [current_pose_quat, np.expand_dims(current_gripper_width, axis=1)], 
                axis=1  # (N,8)
            )

            # Fix 3: Dual filtering (motion valid frames + timestamp normal frames)
            valid_motion_mask = filter_forbidden_frames(state_dict["observation.state"])
            valid_time_mask = np.ones(N, dtype=bool)
            if time_since_start is not None:
                valid_time_mask = filter_abnormal_timestamps(time_since_start, max_interval=0.2)
            valid_mask = valid_motion_mask & valid_time_mask  # Combine masks

            # Build action dictionary (action = next state)
            action_dict = {}
            next_states = np.concatenate(
                [state_dict["observation.state"][1:], state_dict["observation.state"][-1:]], 
                axis=0  # (N,8)
            )
            action_dict["action"] = next_states

            # FPS downsampling with filtering
            selected_steps = [
                step for step in range(N) 
                if step % fps_factor == 0 and valid_mask[step]
            ]
            
            if len(selected_steps) < 2:  # Ensure at least 2 valid frames
                logging.warning(f"Too few valid frames: {len(selected_steps)}, skipping this Episode")
                return None

            # Extract downsampled frame data
            frames = []
            image_observations = {
                "images.rgb.head": camera1_imgs[selected_steps],
                "images.rgb.hand_left": camera3_imgs[selected_steps]
            }

            # Build per-frame data (added local_frame_idx for continuous timestamp generation)
            task_name = episode_path.parent.name  # Get task name from parent directory
            for local_idx, step in enumerate(selected_steps):
                data_dict = {
                    "task": task_name,
                    "observation.state": state_dict["observation.state"][step],
                    "action": action_dict["action"][step],
                    "local_frame_idx": local_idx  # Fix 4: Pass local index for timestamp generation
                }
                frames.append(data_dict)

            # Save images as MP4 videos
            episode_dir = save_path / episode_path.stem
            episode_dir.mkdir(parents=True, exist_ok=True)
            
            video_paths = {
                "images.rgb.head": episode_dir / "head.mp4",
                "images.rgb.hand_left": episode_dir / "hand_left.mp4"
            }
            
            # Save videos (ensure frame rate matches target_fps)
            imageio.mimsave(video_paths["images.rgb.head"], image_observations["images.rgb.head"], fps=target_fps)
            imageio.mimsave(video_paths["images.rgb.hand_left"], image_observations["images.rgb.hand_left"], fps=target_fps)

            return {
                "frames": frames,
                "videos": video_paths,
            }

    except Exception as e:
        logging.error(f"Failed to read HDF5 {episode_path}: {str(e)}")
        return None


def get_all_tasks(src_path: Path, output_path: Path) -> Tuple[Path, Path]:
    """Generate all task source paths and save paths (adapted for scenarios with directly stored HDF5 files)"""
    # Check if source path has subdirectories
    subdirs = [d for d in src_path.glob("*") if d.is_dir()]
    
    if subdirs:
        # If subdirectories exist, each subdirectory is treated as a task
        for task_dir in subdirs:
            yield (task_dir, output_path / task_dir.name)
    else:
        # If no subdirectories, source path itself is treated as a task
        yield (src_path, output_path / src_path.name)


def compute_episode_stats(episode_data: Dict[str, List[str] | np.ndarray], features: Dict) -> Dict:
    """Compute episode statistics"""
    ep_stats = {}
    for key, data in episode_data.items():
        if key not in features:
            continue
            
        ft = features[key]
        if ft["dtype"] == "string":
            continue
        elif ft["dtype"] in ["image", "video"]:
            ep_ft_array = sample_images(data)
            axes_to_reduce = (0, 2, 3)  # Preserve channel dimension
            keepdims = True
        else:
            ep_ft_array = data  # Already numpy array
            axes_to_reduce = 0  # Compute statistics along first axis
            keepdims = data.ndim == 1  # Maintain as np.array

        ep_stats[key] = get_feature_stats(ep_ft_array, axis=axes_to_reduce, keepdims=keepdims)
        if ft["dtype"] in ["image", "video"]:
            ep_stats[key] = {
                k: v if k == "count" else np.squeeze(v / 255.0, axis=0) 
                for k, v in ep_stats[key].items()
            }
    return ep_stats


def sample_images(input_data):
    """Sample images for statistical computation"""
    if isinstance(input_data, str):
        # Sample from video file
        try:
            reader = imageio.get_reader(input_data)
            frames = [frame for frame in reader]
            reader.close()
        except Exception as e:
            logging.error(f"Failed to read video {input_data}: {str(e)}")
            return None
            
        frames_array = np.array(frames)  # Shape: [T, H, W, C]
        frames_array = np.transpose(frames_array, (0, 3, 1, 2))  # Convert to [T, C, H, W]
    elif isinstance(input_data, np.ndarray):
        # Use image array directly
        frames_array = input_data
        if frames_array.ndim == 4:  # [T, H, W, C]
            frames_array = np.transpose(frames_array, (0, 3, 1, 2))  # [T, C, H, W]
            
    sampled_indices = sample_indices(len(frames_array))
    images = None
    
    for i, idx in enumerate(sampled_indices):
        img = frames_array[idx]
        img = auto_downsample_height_width(img)
        if images is None:
            images = np.empty((len(sampled_indices), *img.shape), dtype=np.uint8)
        images[i] = img
        
    return images


def load_local_dataset(episode_path: str, save_path: str, origin_fps=10, target_fps=10):
    """Load single HDF5 file and convert format (Fix 5: Default frame rate changed to 10fps, matching HDF5 actual frame interval)"""
    fps_factor = origin_fps // target_fps
    episode_path = Path(episode_path)
    
    # Find HDF5 files (support .hdf5, .hdf, .h5 formats)
    if episode_path.is_dir():
        hdf5_files = (
            list(episode_path.glob("*.hdf5")) + 
            list(episode_path.glob("*.hdf")) + 
            list(episode_path.glob("*.h5"))
        )
        if not hdf5_files:
            logging.warning(f"No HDF5 files found: {episode_path}")
            return None, None
        episode_path = hdf5_files[0]
    elif episode_path.suffix not in [".hdf5", ".hdf", ".h5"]:
        logging.warning(f"Unsupported file format: {episode_path.suffix}, file: {episode_path}")
        return None, None
        
    if not episode_path.exists():
        logging.warning(f"File does not exist: {episode_path}")
        return None, None
    
    # Load and convert data
    raw_dataset = load_hdf5_data(episode_path, Path(save_path), fps_factor, target_fps)
    if raw_dataset is None:
        return None, None
        
    return raw_dataset["frames"], raw_dataset["videos"]


def save_as_lerobot_dataset(
    task: tuple[Path, Path], 
    repo_id, 
    num_threads, 
    debug, 
    origin_fps=10,  # Fix 6: Default original frame rate changed to 10fps
    target_fps=10,  # Fix 7: Default target frame rate changed to 10fps (no downsampling)
    robot_type="franka", 
    delete_downsampled_videos=True
):
    """Convert all episodes of a single task to LeRobot format"""
    src_path, save_path = task
    logging.info(f"Processing task: {src_path} -> {save_path}")
    
    if save_path.exists():
        if debug:
            logging.info(f"Debug mode: Deleting existing directory {save_path}")
            shutil.rmtree(save_path)
        else:
            logging.info(f"Directory already exists, skipping: {save_path}")
            return

    # Create dataset
    dataset = FrankaDataset.create(
        repo_id=repo_id,
        root=save_path,
        fps=target_fps,
        robot_type=robot_type,
        features=FEATURES,
    )
    
    # Get all episode paths (support .hdf5, .hdf, .h5)
    all_episode_paths = []
    if src_path.is_dir():
        # Recursively find all HDF5-related files
        for ext in ["*.hdf5", "*.hdf", "*.h5"]:
            all_episode_paths.extend([f.as_posix() for f in src_path.glob(f"**/{ext}")])
    
    if not all_episode_paths:
        logging.warning(f"No HDF5 files found: {src_path}")
        return
        
    all_episode_paths = sorted(all_episode_paths)
    logging.info(f"Found {len(all_episode_paths)} HDF5 files")

    # Process episodes
    if debug:
        # Debug mode: only process first 2 episodes
        for episode_path in all_episode_paths[:2]:
            # Fix 8: Reset buffer before processing to avoid errors from previous Episode affecting current one
            dataset.episode_buffer = dataset.create_episode_buffer()
            frames, videos = load_local_dataset(
                episode_path=episode_path, 
                save_path=save_path, 
                origin_fps=origin_fps, 
                target_fps=target_fps
            )
            
            if frames is None or videos is None:
                continue
                
            for frame_data in frames:
                dataset.add_frame(frame_data)
                
            dataset.save_episode(videos=videos)
            
            # Clean up temporary videos
            if delete_downsampled_videos:
                for _, video_path in videos.items():
                    try:
                        shutil.rmtree(os.path.dirname(video_path))
                    except Exception as e:
                        logging.warning(f"Failed to delete temporary video: {e}")
    else:
        # Multi-threaded processing of all episodes
        for batch_index in range(0, len(all_episode_paths), num_threads):
            batch_episodes = all_episode_paths[batch_index:batch_index + num_threads]
            
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = []
                for episode_path in batch_episodes:
                    futures.append(
                        executor.submit(
                            load_local_dataset, 
                            episode_path=episode_path, 
                            save_path=save_path, 
                            origin_fps=origin_fps, 
                            target_fps=target_fps
                        )
                    )
                
                for future in as_completed(futures):
                    try:
                        # Fix 9: Reset buffer before processing
                        dataset.episode_buffer = dataset.create_episode_buffer()
                        frames, videos = future.result()
                        if frames is None or videos is None:
                            continue
                            
                        for frame_data in frames:
                            dataset.add_frame(frame_data)
                            
                        dataset.save_episode(videos=videos)
                        
                        # Clean up temporary videos
                        if delete_downsampled_videos:
                            for _, video_path in videos.items():
                                try:
                                    shutil.rmtree(os.path.dirname(video_path))
                                except Exception as e:
                                    logging.warning(f"Failed to delete temporary video: {e}")
                                    
                    except Exception as e:
                        logging.error(f"Failed to process episode: {str(e)}")
            
            gc.collect()


def main(src_path, save_path, repo_id, num_threads=10, debug=False, origin_fps=10, target_fps=10):
    """Main function (default frame rate changed to 10fps)"""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("conversion.log"),
            logging.StreamHandler()
        ]
    )
    
    logging.info("Starting HDF5 to LeRobot dataset conversion")
    logging.info(f"Source path: {src_path}")
    logging.info(f"Save path: {save_path}")
    logging.info(f"FPS: {origin_fps} -> {target_fps}")
    
    # Validate FPS parameters
    if origin_fps % target_fps != 0:
        raise ValueError(f"Original FPS ({origin_fps}) must be an integer multiple of target FPS ({target_fps})")
    
    # Get all tasks and process them
    tasks = get_all_tasks(Path(src_path), Path(save_path))
    
    if debug:
        # Debug mode: only process first task
        try:
            task = next(tasks)
            save_as_lerobot_dataset(
                task, 
                repo_id, 
                num_threads=num_threads, 
                debug=debug, 
                origin_fps=origin_fps, 
                target_fps=target_fps
            )
        except StopIteration:
            logging.warning("No tasks found")
    else:
        # Process all tasks
        for task in tasks:
            save_as_lerobot_dataset(
                task, 
                repo_id, 
                num_threads=num_threads, 
                debug=debug, 
                origin_fps=origin_fps, 
                target_fps=target_fps
            )
    
    logging.info("Conversion completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HDF5 format Franka robot data to LeRobot format (timestamp issues fixed)")
    parser.add_argument(
        "--src_path",
        type=str,
        required=True,
        help="Source path containing HDF5 data"
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="LeRobot dataset save path"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode, only process first 2 episodes and delete existing directories"
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=10,
        help="Number of processing threads (recommended not to exceed CPU core count)"
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Dataset repository identifier (e.g., franka_0920_v1_dataset)"
    )
    parser.add_argument(
        "--origin_fps",
        type=int,
        default=10,  # Fix 10: Default original frame rate changed to 10fps (matching HDF5 actual frame interval of 0.1 seconds)
        help="Original data FPS (HDF5 frame interval of 0.1 seconds corresponds to 10fps)"
    )
    parser.add_argument(
        "--target_fps",
        type=int,
        default=10,  # Fix 11: Default target frame rate changed to 10fps (no downsampling)
        help="Target FPS (recommended to be consistent with original FPS to avoid timestamp confusion)"
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    main(
        src_path=args.src_path,
        save_path=args.save_path,
        repo_id=args.repo_id,
        num_threads=args.num_threads,
        debug=args.debug,
        origin_fps=args.origin_fps,
        target_fps=args.target_fps
    )
    end_time = time.time()
    logging.info(f"Total time taken: {end_time - start_time:.2f} seconds")