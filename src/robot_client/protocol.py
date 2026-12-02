"""Platform-agnostic policy handshake, layout validation, and wire conversion."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotLayout:
    """Platform-specific mapping between native robot driver fields and policy wire tensors."""

    name: str
    state_action_keys: tuple[str, ...]
    image_keys: tuple[tuple[str, str], ...]
    head_camera: tuple[str, str] | None = None
    rotation_6d_slices: tuple[tuple[int, int], ...] = ()
    gripper_indices: tuple[int, ...] = ()

    @property
    def action_dim(self) -> int:
        return len(self.state_action_keys)

    @property
    def required_cameras(self) -> tuple[str, ...]:
        return tuple(raw_key for raw_key, _ in self.image_keys)

    @property
    def head_raw_key(self) -> str | None:
        return self.head_camera[0] if self.head_camera is not None else None

    @property
    def wire_camera_keys(self) -> tuple[str, ...]:
        keys = [wire_key for _, wire_key in self.image_keys]
        if self.head_camera is not None:
            keys.append(self.head_camera[1])
        return tuple(keys)


@dataclass(frozen=True)
class ServerCapabilities:
    robot_name: str
    layout: RobotLayout
    policy_name: str
    use_length: int
    checkpoint_chunk_size: int
    action_output_dim: int
    prefix_conditioned: bool
    rtc_training_max_delay_steps: int
    task_source: str = "client"
    history_memory: int = 0
    history_stride: int = 1


def _integer(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def parse_and_validate_metadata(
    metadata,
    *,
    layout: RobotLayout,
    expected_robot_name: str | None = None,
    task: str | None = None,
) -> ServerCapabilities:
    robot_name = metadata.get("robot_name")
    if not isinstance(robot_name, str) or not robot_name.strip():
        raise ValueError(f"Server metadata must provide a non-empty robot_name, got {robot_name!r}.")
    if expected_robot_name is not None and robot_name != expected_robot_name:
        raise ValueError(f"Server robot_name {robot_name!r} does not match expected {expected_robot_name!r}.")
    policy_name = metadata.get("policy_name")
    if policy_name not in ("action_policy", "vla") or metadata.get("chunk_ret") is not True:
        raise ValueError("Server must expose an action_policy or vla with chunk_ret=True.")
    if policy_name == "vla" and layout.head_camera is None:
        raise ValueError(f"Layout {layout.name!r} does not define a head camera required for VLA policies.")
    action_dim = _integer(metadata.get("action_output_dim"), "action_output_dim", 1)
    if action_dim != layout.action_dim:
        raise ValueError(f"Layout {layout.name!r} requires a {layout.action_dim}-dimensional action, got {action_dim}.")
    schema = metadata.get("observation_schema")
    if isinstance(schema, dict) and isinstance(schema.get("cameras"), list):
        provided = set(layout.wire_camera_keys)
        missing = [cam for cam in schema["cameras"] if cam not in provided]
        if missing:
            raise ValueError(
                f"Layout {layout.name!r} is missing server camera key(s): {', '.join(missing)}."
            )
    use_length = _integer(metadata.get("use_length"), "use_length", 1)
    chunk_size = _integer(metadata.get("checkpoint_chunk_size"), "checkpoint_chunk_size", use_length)
    if metadata.get("action_chunk_timebase", "request_observation") != "request_observation":
        raise ValueError("Server action chunks must be relative to the request observation tick.")
    prefix_conditioned = metadata.get("prefix_conditioned", False)
    if not isinstance(prefix_conditioned, bool):
        raise ValueError("prefix_conditioned must be a boolean.")
    max_delay = _integer(
        metadata.get("rtc_training_max_delay_steps", 0), "rtc_training_max_delay_steps", int(prefix_conditioned)
    )
    task_source = metadata.get("task_source", "client")
    if policy_name == "vla" and task_source != "server" and (not isinstance(task, str) or not task.strip()):
        raise ValueError("This VLA server requires a non-empty --task.")
    memory = _integer(metadata.get("history_memory", 0), "history_memory", 0)
    stride = _integer(metadata.get("history_stride", 1), "history_stride", int(memory > 0))
    return ServerCapabilities(
        robot_name, layout, policy_name, use_length, chunk_size, action_dim, prefix_conditioned, max_delay,
        task_source, memory, stride,
    )


def validate_rotation_6d(r6) -> None:
    rotation = np.asarray(r6, dtype=np.float64)
    if rotation.ndim == 0 or rotation.shape[-1] != 6 or not np.isfinite(rotation).all():
        raise ValueError("Expected finite 6D rotation columns.")
    first, second = rotation[..., :3], rotation[..., 3:]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm <= 1e-6):
        raise ValueError("Degenerate 6D rotation first column.")
    unit = first / norm
    orthogonal = second - np.sum(unit * second, axis=-1, keepdims=True) * unit
    if np.any(np.linalg.norm(orthogonal, axis=-1) <= 1e-6):
        raise ValueError("Degenerate 6D rotation second column.")


def _validate_action_rows(rows, layout: RobotLayout) -> None:
    if not np.isfinite(rows).all():
        raise ValueError("Action contains non-finite values.")
    for start, end in layout.rotation_6d_slices:
        validate_rotation_6d(rows[..., start:end])


def validate_and_sanitize_action_chunk(
    raw_action, *, use_length: int, layout: RobotLayout, expected_prefix=None,
) -> np.ndarray:
    raw = np.asarray(raw_action)
    if raw.shape != (use_length, layout.action_dim) or raw.dtype.kind not in "iuf":
        raise ValueError(
            f"Expected numeric action shape {(use_length, layout.action_dim)}, got {raw.shape} ({raw.dtype})."
        )
    if not np.isfinite(raw).all():
        raise ValueError("Action contains non-finite values.")
    if expected_prefix is not None and not np.array_equal(raw[:len(expected_prefix)], expected_prefix):
        raise ValueError("Server changed the committed RTC action prefix.")
    with np.errstate(over="ignore", invalid="ignore"):
        chunk = np.array(raw, dtype=np.float32, order="C", copy=True)
    _validate_action_rows(chunk, layout)
    if layout.gripper_indices:
        indices = list(layout.gripper_indices)
        chunk[:, indices] = np.clip(chunk[:, indices], 0.0, 1.0)
    return chunk


def action_vector_to_robot_dict(exec_row, layout: RobotLayout) -> dict[str, float]:
    row = np.asarray(exec_row)
    if row.shape != (layout.action_dim,) or row.dtype.kind not in "iuf":
        raise ValueError(f"Expected one numeric {layout.action_dim}D {layout.name} action.")
    _validate_action_rows(row, layout)
    if layout.gripper_indices:
        grippers = row[list(layout.gripper_indices)]
        if np.any((grippers < 0.0) | (grippers > 1.0)):
            raise ValueError("Executable gripper actions must be within [0, 1].")
    return dict(zip(layout.state_action_keys, map(float, row)))


def validate_rgb_image(img, name: str) -> np.ndarray:
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3
            or img.shape[-1] != 3 or min(img.shape[:2]) == 0 or not img.flags.c_contiguous):
        raise ValueError(f"{name} must be a contiguous uint8 RGB image with shape (H, W, 3).")
    return img


class HeadHistoryBuffer:
    def __init__(self, history_memory: int, history_stride: int):
        self._memory = history_memory
        self._stride = history_stride
        self._frames = deque(maxlen=history_memory * history_stride + 1)

    def append(self, image) -> None:
        frame = validate_rgb_image(image, "head")
        if self._frames and self._frames[-1].shape != frame.shape:
            raise ValueError("Head image dimensions changed during the episode.")
        self._frames.append(frame.copy())

    def snapshot(self) -> np.ndarray:
        if not self._frames:
            raise ValueError("No head frame has been captured.")
        if self._memory == 0:
            return self._frames[-1].copy()
        last = len(self._frames) - 1
        return np.stack([
            self._frames[max(0, last - offset * self._stride)]
            for offset in range(self._memory, -1, -1)
        ])

    def clear(self) -> None:
        self._frames.clear()


def build_policy_observation(raw_obs, caps: ServerCapabilities, *, head_history=None, task=None) -> dict:
    layout = caps.layout
    with np.errstate(over="ignore", invalid="ignore"):
        state = np.asarray([raw_obs[key] for key in layout.state_action_keys], dtype=np.float32)
    if state.shape != (caps.action_output_dim,) or not np.isfinite(state).all():
        raise ValueError(f"Expected one finite state value per {layout.name} field.")
    payload = {"observation.state": state}
    for raw_key, wire_key in layout.image_keys:
        payload[wire_key] = validate_rgb_image(raw_obs[raw_key], raw_key).copy()
    if caps.policy_name == "vla":
        if head_history is None or layout.head_camera is None:
            raise ValueError("VLA observations require head history.")
        _, head_wire_key = layout.head_camera
        payload[head_wire_key] = head_history.snapshot()
        if caps.task_source != "server":
            payload["task"] = task
    return payload
