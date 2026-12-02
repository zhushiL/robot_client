"""Base abstractions, shared validation helpers, and generic dry-run env for robot platforms."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
import threading
from typing import Any, Protocol

import numpy as np

from ..protocol import RobotLayout

TCP_AXES = ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6")
LEFT_TCP_KEYS = tuple(f"left_tcp.{axis}" for axis in TCP_AXES)
RIGHT_TCP_KEYS = tuple(f"right_tcp.{axis}" for axis in TCP_AXES)


def validate_camera_mapping(
    cameras: Mapping[str, Any],
    *,
    required_cameras: tuple[str, ...],
    head_camera: str | None,
    autodiscover: bool,
    color_mode,
) -> None:
    expected = (*required_cameras, *((head_camera,) if head_camera is not None else ()))
    for name in expected:
        if name not in cameras:
            if name == head_camera or not autodiscover:
                raise ValueError(f"Recipe requires the {name} policy camera.")
        elif color_mode(cameras[name]) != "rgb":
            raise ValueError(f"Policy camera {name} must output RGB (color_mode: rgb).")


class RobotEnv(Protocol):
    def connect(self) -> None: ...
    def reset(self, stop_event: threading.Event | None = None) -> None: ...
    def get_observation(self) -> dict: ...
    def send_action(self, action: dict[str, float]) -> None: ...
    def close(self) -> None: ...


class DryRunRobotEnv:
    """Hardware-free environment synthesizing valid observations for any RobotLayout."""

    _ROTATION_PRESETS = (
        (0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    )
    _GRIPPER_PRESETS = (0.27, 0.81, 0.45, 0.63)
    _CAMERA_PALETTES = ((70, 120), (160, 20), (30, 240), (200, 90))

    def __init__(self, layout: RobotLayout):
        self._layout = layout
        self.sent_actions: list[dict[str, float]] = []
        self._tick = 0

    def connect(self) -> None:
        pass

    def reset(self, stop_event: threading.Event | None = None) -> None:
        self._tick = 0

    def get_observation(self) -> dict:
        tick = self._tick
        self._tick += 1
        values = [0.45 + idx * 0.01 for idx in range(self._layout.action_dim)]
        if values:
            values[0] = 0.45 + tick * 0.0001
        for rot_idx, (start, end) in enumerate(self._layout.rotation_6d_slices):
            preset = self._ROTATION_PRESETS[rot_idx % len(self._ROTATION_PRESETS)]
            values[start:end] = list(preset[: end - start])
        for grip_idx, index in enumerate(self._layout.gripper_indices):
            values[index] = self._GRIPPER_PRESETS[grip_idx % len(self._GRIPPER_PRESETS)]

        obs: dict[str, Any] = dict(zip(self._layout.state_action_keys, values))
        cameras = list(self._layout.required_cameras)
        if self._layout.head_raw_key is not None and self._layout.head_raw_key not in cameras:
            cameras.append(self._layout.head_raw_key)
        for cam_idx, name in enumerate(cameras):
            green, blue = self._CAMERA_PALETTES[cam_idx % len(self._CAMERA_PALETTES)]
            img = np.empty((8, 10, 3), dtype=np.uint8)
            img[:] = (tick % 256, green, blue)
            img[0, 0, 2] = (blue + 1) % 256
            obs[name] = img
        return obs

    def send_action(self, action: dict[str, float]) -> None:
        self.sent_actions.append(action.copy())

    def close(self) -> None:
        pass


class RobotPlatform(ABC):
    """Adapter binding one physical robot platform to its recipes, layout, and driver env."""

    robot_type: str
    default_recipe: str
    layout: RobotLayout

    @abstractmethod
    def inspect_recipe(
        self, robot_block: dict, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
    ) -> dict:
        """Validate a recipe's `robot:` YAML mapping before hardware construction."""

    @abstractmethod
    def load_robot_config(
        self, robot_block: dict, *, recipe_path=None, require_head_camera: bool = False,
        layout: RobotLayout | None = None, **overrides,
    ) -> Any:
        """Decode and apply CLI overrides to the underlying hardware robot config."""

    def create_dry_run_env(self, layout: RobotLayout) -> RobotEnv:
        return DryRunRobotEnv(layout)

    @abstractmethod
    def create_real_env(
        self, config: Any, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool | None = None,
    ) -> RobotEnv:
        """Construct the real hardware environment (connection happens on connect())."""
