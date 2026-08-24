from collections.abc import Iterator, Sequence
import bisect
import json
import logging
import multiprocessing
import os
from pathlib import Path
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.datasets.lerobot_dataset as lerobot_dataset
from lerobot.constants import HF_LEROBOT_HOME
from lerobot.datasets.video_utils import decode_video_frames
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


def _read_lerobot_task_map(path: Path) -> dict[int, str]:
    """Read both standard v3 task tables and the legacy 8.20 conversion."""
    columns = parquet.read_table(path).to_pydict()
    text_key = "task" if "task" in columns else "__index_level_0__"
    return {
        int(idx): str(task)
        for idx, task in zip(columns["task_index"], columns[text_key], strict=True)
    }


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


class LocalAggregateLeRobotDataset(Dataset):
    """Reader for the local LeRobot 3.0 aggregate layout used by dataset 8.20.

    The installed LeRobot version in this environment only understands the older
    per-episode layout.  The converter that produced 8.20 stores all parquet rows
    in one file and concatenates each camera into a small number of MP4 chunks.
    This adapter keeps the source dataset untouched and exposes the same sample
    contract that openpi's transforms expect.
    """

    def __init__(
        self,
        root: Path,
        action_horizon: int,
        fps: float = 30.0,
        *,
        episode_indices: Sequence[int] | None = None,
    ):
        self.root = root
        self.action_horizon = action_horizon
        self.fps = fps
        with (root / "meta" / "info.json").open() as f:
            info = json.load(f)
        self._camera_features = tuple(
            key
            for key, feature in info.get("features", {}).items()
            if key.startswith("observation.images.") and feature.get("dtype") == "video"
        )
        if not self._camera_features:
            raise ValueError(f"No video observation features declared in {root / 'meta' / 'info.json'}")
        data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"No parquet files found under {root / 'data'}")
        table = pa.concat_tables([parquet.read_table(path) for path in data_files])
        columns = table.to_pydict()
        self._columns = columns
        self._episode_index = np.asarray(columns["episode_index"], dtype=np.int64)
        self._frame_index = np.asarray(columns["frame_index"], dtype=np.int64)
        self._state = np.asarray(columns["observation.state"], dtype=np.float32)
        self._actions = np.asarray(columns["action"], dtype=np.float32)
        self._task_index = np.asarray(columns["task_index"], dtype=np.int64)
        self._timestamp = np.asarray(columns["timestamp"], dtype=np.float32)
        self._task_map = _read_lerobot_task_map(root / "meta" / "tasks.parquet")
        self._episode_starts = np.flatnonzero(
            np.r_[True, self._episode_index[1:] != self._episode_index[:-1]]
        ).astype(np.int64)
        self._episode_ends = np.r_[self._episode_starts[1:], len(self._episode_index)].astype(np.int64)
        self._episode_to_position = {
            int(ep): i for i, ep in enumerate(self._episode_index[self._episode_starts])
        }
        if episode_indices is None:
            self._sample_indices = np.arange(len(self._episode_index), dtype=np.int64)
        else:
            allowed = np.isin(self._episode_index, np.asarray(list(episode_indices), dtype=np.int64))
            self._sample_indices = np.flatnonzero(allowed).astype(np.int64)

        # Aggregate video chunks are ordered by file index and contain all frames
        # in dataset order.  stream.frames is available without decoding.
        self._video_files: dict[str, list[Path]] = {}
        self._video_boundaries: dict[str, list[int]] = {}
        for feature_key in self._camera_features:
            files = sorted(
                (root / "videos" / feature_key / "chunk-000").glob("file-*.mp4"),
                key=lambda p: int(p.stem.split("-")[-1]),
            )
            if not files:
                raise FileNotFoundError(f"No video files found for {feature_key}")
            if len(files) == 1:
                # Every UMI session has one MP4 per camera and info/parquet agree
                # on total_frames. Avoid a full network-filesystem MP4 scan at
                # every worker startup merely to recover this known boundary.
                boundaries = [0, len(self._episode_index)]
            else:
                boundaries = [0]
                for path in files:
                    import av

                    container = av.open(str(path))
                    frames = container.streams.video[0].frames
                    container.close()
                    if not frames:
                        raise RuntimeError(f"Could not read frame count from {path}")
                    boundaries.append(boundaries[-1] + int(frames))
            if boundaries[-1] < len(self._episode_index):
                raise RuntimeError(
                    f"Video {feature_key} has {boundaries[-1]} frames but parquet has {len(self._episode_index)}"
                )
            self._video_files[feature_key] = files
            self._video_boundaries[feature_key] = boundaries

        # Keep a small per-worker cache of the last decoded frame.  It helps when
        # neighbouring indices are sampled during smoke tests without retaining
        # the large videos in memory.
        self._last_decoded_key: tuple[str, int] | None = None
        self._last_decoded_frame: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self._sample_indices)

    def _decode_frame(self, video_key: str, global_index: int) -> np.ndarray:
        boundaries = self._video_boundaries[video_key]
        file_index = min(len(boundaries) - 2, bisect.bisect_right(boundaries, global_index) - 1)
        local_index = global_index - boundaries[file_index]
        cache_key = (video_key, global_index)
        cached = self._last_decoded_frame if self._last_decoded_key == cache_key else None
        if cached is None:
            frames = decode_video_frames(
                self._video_files[video_key][file_index],
                [local_index / self.fps],
                tolerance_s=0.1,
                backend="pyav",
            )
            cached = frames[0].contiguous()
            self._last_decoded_key = cache_key
            self._last_decoded_frame = cached
        return cached.numpy()

    def __getitem__(self, index: SupportsIndex) -> dict:
        row = int(self._sample_indices[index.__index__()])
        ep = int(self._episode_index[row])
        ep_pos = self._episode_to_position[ep]
        ep_start = int(self._episode_starts[ep_pos])
        ep_end = int(self._episode_ends[ep_pos])
        query_rows = np.minimum(np.arange(row, row + self.action_horizon), ep_end - 1)

        item = {
            "observation.state": self._state[row],
            "action": self._actions[query_rows],
            "episode_index": np.int64(ep),
            "frame_index": self._frame_index[row],
            "index": np.int64(row),
            "task_index": self._task_index[row],
            "task": self._task_map[int(self._task_index[row])],
            "timestamp": self._timestamp[row],
        }
        # openpi's repack transform maps these source camera names onto cam1/2/3.
        for feature_key in self._camera_features:
            item[feature_key] = self._decode_frame(feature_key, row)
        return item


class ConcatenatedDataset(Dataset):
    """Concatenate local datasets without rewriting their parquet or video files."""

    def __init__(self, datasets: Sequence[Dataset]):
        if not datasets:
            raise ValueError("At least one dataset is required")
        self._datasets = tuple(datasets)
        self._boundaries = np.cumsum([0, *(len(dataset) for dataset in datasets)])

    def __len__(self) -> int:
        return int(self._boundaries[-1])

    def __getitem__(self, index: SupportsIndex) -> dict:
        global_index = index.__index__()
        if global_index < 0:
            global_index += len(self)
        if global_index < 0 or global_index >= len(self):
            raise IndexError(global_index)
        dataset_index = int(np.searchsorted(self._boundaries, global_index, side="right") - 1)
        local_index = global_index - int(self._boundaries[dataset_index])
        return self._datasets[dataset_index][local_index]


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    *,
    episode_indices: Sequence[int] | None = None,
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    # 8.20 is a local LeRobot 3.0 aggregate dataset.  Handle it directly because
    # the pinned LeRobot dependency only supports the older v2.1 file layout.
    local_root = Path(os.environ.get("HF_LEROBOT_HOME", str(HF_LEROBOT_HOME))) / repo_id
    info_path = local_root / "meta" / "info.json"
    if info_path.exists():
        with info_path.open() as f:
            info = json.load(f)
        if str(info.get("codebase_version", "")).startswith("v3"):
            dataset = LocalAggregateLeRobotDataset(
                local_root,
                action_horizon,
                info.get("fps", 30),
                episode_indices=episode_indices,
            )
            if data_config.prompt_from_task:
                tasks_path = local_root / "meta" / "tasks.parquet"
                task_map = _read_lerobot_task_map(tasks_path)
                dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(task_map)])
            return dataset

    # UMI capture sessions are kept as separate immutable LeRobot v3 datasets
    # under one date directory.  Concatenate every child at load time so all
    # episodes participate in training without copying/re-encoding videos.
    child_roots = sorted(
        path.parent.parent
        for path in local_root.glob("*/meta/info.json")
    )
    if child_roots:
        children: list[Dataset] = []
        for child_root in child_roots:
            with (child_root / "meta" / "info.json").open() as f:
                child_info = json.load(f)
            if not str(child_info.get("codebase_version", "")).startswith("v3"):
                raise ValueError(f"Unsupported child dataset version in {child_root}")
            child: Dataset = LocalAggregateLeRobotDataset(
                child_root,
                action_horizon,
                child_info.get("fps", 30),
            )
            if data_config.prompt_from_task:
                task_map = _read_lerobot_task_map(child_root / "meta" / "tasks.parquet")
                child = TransformedDataset(child, [_transforms.PromptFromLeRobotTask(task_map)])
            children.append(child)
        dataset = ConcatenatedDataset(children)
        logging.info(
            "Loaded %d local LeRobot v3 datasets (%d frames) from %s",
            len(children), len(dataset), local_root,
        )
        return dataset

    def load_excluded_episodes_from_jsonl(jsonl_path: str | Path) -> set[int]:
        """从 JSONL 文件加载要排除的 episode indices"""
        excluded = set()
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    excluded.add(item["episode_index"])
        return excluded

    def get_valid_episodes(
        dataset_meta: lerobot_dataset.LeRobotDatasetMetadata,
        excluded_jsonl: str | Path | None = None,
    ) -> list[int]:
        """获取有效的 episode 列表"""
        all_episodes = set(range(dataset_meta.total_episodes))
        # quality_check.jsonl is optional; datasets without one simply exclude nothing.
        if excluded_jsonl and Path(excluded_jsonl).exists():
            excluded = load_excluded_episodes_from_jsonl(excluded_jsonl)
        else:
            excluded = set()
        valid_episodes = sorted(all_episodes - excluded)
        print(f"总 episodes: {dataset_meta.total_episodes}, 排除: {len(excluded)}, 有效: {len(valid_episodes)}")

        return valid_episodes

    # 使用
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)

    valid_episodes = get_valid_episodes(
        dataset_meta,
        excluded_jsonl=HF_LEROBOT_HOME / repo_id / "meta" / "filter.jsonl"
    )

    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        },
        episodes=valid_episodes,
    )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def _get_episode_split(
    data_config: _config.DataConfig,
    *,
    validation_split: float,
    seed: int,
    validation: bool,
) -> Sequence[int] | None:
    """Return deterministic train/validation episode IDs for the local aggregate dataset."""
    if data_config.repo_id in (None, "fake"):
        raise ValueError("Episode-level validation requires a real LeRobot dataset.")

    local_root = Path(os.environ.get("HF_LEROBOT_HOME", str(HF_LEROBOT_HOME))) / data_config.repo_id
    info_path = local_root / "meta" / "info.json"
    if not info_path.exists():
        raise NotImplementedError("Episode-level validation is currently implemented for local LeRobot v3 datasets only.")

    with info_path.open() as f:
        info = json.load(f)
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise NotImplementedError("Episode-level validation is currently implemented for local LeRobot v3 datasets only.")

    data_files = sorted((local_root / "data").glob("chunk-*/file-*.parquet"))
    table = pa.concat_tables([parquet.read_table(path, columns=["episode_index"]) for path in data_files])
    episode_ids = np.unique(np.asarray(table["episode_index"], dtype=np.int64))
    if len(episode_ids) < 2:
        raise ValueError("At least two episodes are required for a train/validation split.")

    rng = np.random.default_rng(seed)
    shuffled = episode_ids.copy()
    rng.shuffle(shuffled)
    val_count = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * validation_split))))
    val_ids = np.sort(shuffled[:val_count])
    train_ids = np.sort(shuffled[val_count:])
    selected = val_ids if validation else train_ids
    logging.info(
        "Episode split: %s=%d episodes, IDs=%s",
        "validation" if validation else "train",
        len(selected),
        selected.tolist(),
    )
    return selected.tolist()


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
    validation: bool = False,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
        validation: If true, use the deterministic episode-level validation split.
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    episode_indices = None
    if config.validation_split > 0:
        episode_indices = _get_episode_split(
            data_config,
            validation_split=config.validation_split,
            seed=config.validation_seed,
            validation=validation,
        )

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        episode_indices=episode_indices,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    episode_indices: Sequence[int] | None = None,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(
        data_config,
        action_horizon,
        model_config,
        episode_indices=episode_indices,
    )
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    local_num_workers = num_workers
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        if jax.process_count() > 1:
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=jax.process_count(),
                rank=jax.process_index(),
                shuffle=shuffle,
                seed=seed,
                drop_last=True,
            )
            if num_workers > 0:
                local_num_workers = max(1, num_workers // jax.process_count())
        local_batch_size = batch_size // jax.process_count()

    logging.info("local_batch_size: %d, local_num_workers: %d", local_batch_size, local_num_workers)
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=local_num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._sampler = sampler

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        epoch = 0
        while True:
            if isinstance(self._sampler, torch.utils.data.distributed.DistributedSampler):
                self._sampler.set_epoch(epoch)
                epoch += 1
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
