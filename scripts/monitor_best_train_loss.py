#!/usr/bin/env python3
"""Archive every record-low training-loss checkpoint without stopping training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def scalar_losses(tensorboard_dir: Path) -> dict[int, float]:
    accumulator = EventAccumulator(str(tensorboard_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    return {event.step: float(event.value) for event in accumulator.Scalars("loss")}


def complete_steps(checkpoint_dir: Path) -> list[int]:
    result = []
    for path in checkpoint_dir.iterdir():
        if not path.name.isdigit() or not path.is_dir():
            continue
        if all((path / name).exists() for name in ("_CHECKPOINT_METADATA", "params", "train_state")):
            result.append(int(path.name))
    return sorted(result)


def hardlink_tree(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary, copy_function=os.link)
    temporary.rename(destination)


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"best_step": None, "best_loss": float("inf"), "history": []}


def write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def scan(checkpoint_dir: Path, archive_dir: Path) -> None:
    state_path = archive_dir / "best_train_loss.json"
    state = load_state(state_path)
    losses = scalar_losses(checkpoint_dir / "tensorboard")
    for step in complete_steps(checkpoint_dir):
        loss = losses.get(step)
        if loss is None or loss >= float(state["best_loss"]):
            continue
        destination = archive_dir / str(step)
        if not destination.exists():
            hardlink_tree(checkpoint_dir / str(step), destination)
        state["best_step"] = step
        state["best_loss"] = loss
        state["history"].append(
            {"step": step, "loss": loss, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        )
        write_state(state_path, state)
        print(f"New best training-loss checkpoint: step={step} loss={loss:.9f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--interval", type=float, default=60.0)
    args = parser.parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()
    archive_dir = checkpoint_dir.parent / f"{checkpoint_dir.name}_best_train_loss"
    archive_dir.mkdir(parents=True, exist_ok=True)
    print(f"Watching {checkpoint_dir}", flush=True)
    print(f"Archiving record lows to {archive_dir}", flush=True)
    while True:
        try:
            scan(checkpoint_dir, archive_dir)
        except Exception as exc:
            print(f"Scan failed ({type(exc).__name__}): {exc}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
