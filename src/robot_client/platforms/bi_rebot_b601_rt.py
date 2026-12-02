"""BiRebot B601 RT platform adapter."""

from dataclasses import fields, replace
import logging
from pathlib import Path
import time

from ..protocol import RobotLayout
from .base import LEFT_TCP_KEYS, RIGHT_TCP_KEYS, RobotEnv, RobotPlatform, validate_camera_mapping

logger = logging.getLogger(__name__)

# Native BiRebotB601RT feature order (use_joint_observation=False):
# left TCP [0:9], left gripper [9], right TCP [10:19], right gripper [19].
BI_REBOT_LAYOUT = RobotLayout(
    name="rebot",
    state_action_keys=(*LEFT_TCP_KEYS, "left_gripper.pos", *RIGHT_TCP_KEYS, "right_gripper.pos"),
    image_keys=(
        ("left_left_wrist", "observation.images.left_left_wrist"),
        ("right_right_wrist", "observation.images.right_right_wrist"),
    ),
    head_camera=("head", "observation.images.head"),
    rotation_6d_slices=((3, 9), (13, 19)),
    gripper_indices=(9, 19),
)


def _required_cameras(layout: RobotLayout | None, *, require_head_camera: bool) -> tuple[tuple[str, ...], str | None]:
    active = layout or BI_REBOT_LAYOUT
    head = active.head_raw_key if require_head_camera else None
    return active.required_cameras, head


def _collect_yaml_cameras(robot_block: dict) -> dict:
    cameras = dict(robot_block.get("cameras") or {})
    for side in ("left", "right"):
        arm = robot_block.get(f"{side}_arm_config") or {}
        for name, cfg in (arm.get("cameras") or {}).items():
            cameras[f"{side}_{name}"] = cfg
    return cameras


def _arm_autodiscovers(arm_block: dict) -> bool:
    gripper = arm_block.get("gripper")
    return isinstance(gripper, dict) and gripper.get("auto_discover_cameras") is True


def _validate_driver_cameras(robot, *, require_head_camera: bool, layout: RobotLayout | None) -> None:
    wrists, head = _required_cameras(layout, require_head_camera=require_head_camera)
    validate_camera_mapping(
        robot.cameras,
        required_cameras=wrists,
        head_camera=head,
        autodiscover=False,
        color_mode=lambda camera: getattr(getattr(camera, "config", camera), "color_mode", "rgb"),
    )


class BiRebotRealEnv:
    def __init__(
        self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool = True,
    ):
        self._config = config
        self._require_head_camera = require_head_camera
        self._layout = layout or BI_REBOT_LAYOUT
        self._go_to_start = go_to_start
        self._robot = None
        self._first_reset = True

    def connect(self):
        from lerobot.robots import make_robot_from_config

        self._robot = make_robot_from_config(self._config)
        _validate_driver_cameras(
            self._robot, require_head_camera=self._require_head_camera, layout=self._layout,
        )
        try:
            self._robot.connect(calibrate=False, go_to_start=self._go_to_start)
        except BaseException:
            self._robot.disconnect(reset=False)
            raise

    def reset(self, stop_event=None, move_timeout_s=20.0):
        robot = self._robot
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Robot reset interrupted.")
        if self._first_reset:
            self._first_reset = False
            if self._go_to_start:
                return
        if not self._go_to_start:
            return
        if robot.rt_moving:
            raise RuntimeError("Cannot start robot reset while an arm is already moving.")
        robot.reset_to_initial_position()
        deadline = time.monotonic() + move_timeout_s
        while robot.rt_moving:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Robot reset interrupted.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for BiRebot B601 reset after {move_timeout_s:g} s.")
            if stop_event is None:
                time.sleep(min(0.01, remaining))
            else:
                stop_event.wait(min(0.01, remaining))

    def get_observation(self):
        return self._robot.get_observation()

    def send_action(self, action):
        self._robot.send_action(action)

    def close(self):
        if self._robot is not None:
            robot = self._robot
            self._robot = None
            if getattr(self._config, "reset_on_exit", False):
                logger.warning("Disconnect returns both BiRebot B601 arms to zero before stopping controllers.")
            robot.disconnect()


class BiRebotB601RTPlatform(RobotPlatform):
    robot_type = "bi_rebot_b601_rt"
    default_recipe = "dm-taccap00-09"
    layout = BI_REBOT_LAYOUT

    def inspect_recipe(
        self, robot_block: dict, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
    ) -> dict:
        if robot_block.get("type") != self.robot_type:
            raise ValueError(f"Recipe must declare robot.type: {self.robot_type}.")
        autodiscover = True
        for side in ("left", "right"):
            arm = robot_block.get(f"{side}_arm_config")
            if not isinstance(arm, dict):
                raise ValueError(f"{self.robot_type} requires {side}_arm_config mapping.")
            if arm.get("use_joint_observation", False) is not False:
                raise ValueError(f"{side}: use_joint_observation must be false for Cartesian 20D policies.")
            gripper = arm.get("gripper")
            if not isinstance(gripper, dict) or not isinstance(gripper.get("type"), str) or not gripper["type"]:
                raise ValueError(f"{side}: external typed gripper (e.g. taccap_follower) is required.")
            autodiscover = autodiscover and _arm_autodiscovers(arm)
        top_cameras = robot_block.get("cameras", {})
        if not isinstance(top_cameras, dict) or not all(isinstance(camera, dict) for camera in top_cameras.values()):
            raise ValueError("Recipe cameras must be a mapping of camera names to configs.")
        cameras = _collect_yaml_cameras(robot_block)
        wrists, head = _required_cameras(layout, require_head_camera=require_head_camera)
        validate_camera_mapping(
            cameras,
            required_cameras=wrists,
            head_camera=head,
            autodiscover=autodiscover,
            color_mode=lambda camera: camera.get("color_mode", "rgb"),
        )
        return robot_block

    def load_robot_config(
        self, robot_block: dict, *, recipe_path=None, require_head_camera: bool = False,
        layout: RobotLayout | None = None, **overrides,
    ):
        block = dict(self.inspect_recipe(robot_block, require_head_camera=require_head_camera, layout=layout))
        for side in ("left", "right"):
            arm = dict(block[f"{side}_arm_config"])
            if arm.get("urdf_path") and recipe_path is not None:
                urdf = Path(arm["urdf_path"]).expanduser()
                if not urdf.is_absolute():
                    resolved = next((p / urdf for p in Path(recipe_path).resolve().parents if (p / urdf).is_file()), None)
                    if resolved is not None:
                        arm["urdf_path"] = str(resolved.resolve())
            block[f"{side}_arm_config"] = arm

        import draccus
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
        from lerobot.cameras.xense.configuration_xense import XenseTactileCameraConfig  # noqa: F401
        from lerobot.robots.bi_rebot_b601_rt.config_bi_rebot_b601_rt import BiRebotB601RTConfig  # noqa: F401
        from lerobot.robots.config import RobotConfig

        config = draccus.decode(RobotConfig, block)
        overrides = {key: value for key, value in overrides.items() if value is not None}
        robot_fields = {field.name for field in fields(config) if field.init}
        unknown = overrides.keys() - robot_fields
        if unknown:
            raise ValueError(f"Unknown hardware overrides for {self.robot_type}: {', '.join(sorted(unknown))}.")
        if overrides:
            config = replace(config, **overrides)
        for side in ("left", "right"):
            arm = getattr(config, f"{side}_arm_config")
            if arm.use_joint_observation:
                raise ValueError(f"{side}: use_joint_observation must be false for Cartesian 20D policies.")
            if arm.gripper is None:
                raise ValueError(f"{side}: external gripper is required for normalized [0, 1] gripper actions.")
        return config

    def create_real_env(
        self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool | None = None,
    ) -> RobotEnv:
        start = True if go_to_start is None else go_to_start
        if start:
            for side in ("left", "right"):
                if getattr(config, f"{side}_arm_config").reset_position_rad is None:
                    raise ValueError(f"{side}: reset_position_rad is required when go_to_start is true.")
        return BiRebotRealEnv(
            config, require_head_camera=require_head_camera, layout=layout, go_to_start=start,
        )
