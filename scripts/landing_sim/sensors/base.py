"""
The Sensor interface. A new sensor is a subclass with capture() and save(); the generator then
records it, writes its calibration and merges its ground-truth and summary fields, without any
change to the frame loop.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..flight import AircraftState
from ..geometry import Mount
from ..scene import Scene


@dataclass
class FrameContext:
    """Everything a sensor needs to capture one frame."""
    index: int                          # 1-based frame number
    state: AircraftState
    scene: Scene
    target_pos: list                    # target centre positions at state.t (same order as scene.targets)
    rng: np.random.Generator            # the shared sensor-noise stream (call order = sensor order)


@dataclass
class Measurement:
    data: dict                                           # what save() writes
    ground_truth: dict = field(default_factory=dict)     # merged into gt_NNNN.mat
    summary: dict = field(default_factory=dict)          # merged into the per-frame summary


class Sensor(ABC):
    """A body-mounted sensor. `name` is also its output sub-directory."""

    name = "sensor"
    label = "Sensor"                                     # dataset_summary "sensors" entry

    def __init__(self, mount: Mount):
        self.mount = mount

    def pose(self, state):
        """(world origin, sensor->world rotation)."""
        return self.mount.pose(state)

    @abstractmethod
    def capture(self, ctx: FrameContext) -> Measurement:
        ...

    @abstractmethod
    def save(self, m: Measurement, out_dir: str, frame_idx: int):
        ...

    def calibration(self) -> dict:
        """Top-level entries of calibration_metadata.mat."""
        return {}

    def dataset_info(self) -> dict:
        """Extra top-level entries of dataset_summary.json."""
        return {}

    def describe(self, scenario) -> str:
        """Optional start-up line printed by the generator."""
        return ""

    def output_dir(self, out_dir):
        return os.path.join(out_dir, self.name)
