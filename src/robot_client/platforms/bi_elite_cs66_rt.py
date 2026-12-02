"""BiElite CS66 RT platform adapter."""

from dataclasses import fields, replace
import logging
import time

from ..protocol import RobotLayout
from .base import LEFT_TCP_KEYS, RIGHT_TCP_KEYS, RobotEnv, RobotPlatform, validate_camera_mapping

logger = logging.getLogger(__name__)

# Native BiEliteCS66RT feature order (cartesian_servo, observe_tcp=True, observe_joints=False):
# left TCP [0:9], left gripper [9], right TCP [10:19], right gripper [19].
BI_ELITE_LAYOUT = RobotLayout(
    name="elite",
    state_action_keys=(*LEFT_TCP_KEYS, "left_gripper.pos", *RIGHT_TCP_KEYS, "right_gripper.pos"),
    image_keys=(
        ("left_wrist", "observation.images.left_wrist"),
        ("right_wrist", "observation.images.right_wrist"),
    ),
    head_camera=("head", "observation.images.head"),
    rotation_6d_slices=((3, 9), (13, 19)),
    gripper_indices=(9, 19),
)


def _required_cameras(layout: RobotLayout | None, *, require_head_camera: bool) -> tuple[tuple[str, ...], str | None]:
    active = layout or BI_ELITE_LAYOUT
    head = active.head_raw_key if require_head_camera else None
    return active.required_cameras, head


def validate_bi_elite_cameras(
    cameras, *, require_head_camera: bool, autodiscover: bool, layout: RobotLayout | None = None,
):
    wrists, head = _required_cameras(layout, require_head_camera=require_head_camera)
    validate_camera_mapping(
        cameras,
        required_cameras=wrists,
        head_camera=head,
        autodiscover=autodiscover,
        color_mode=lambda camera: getattr(getattr(camera, "config", camera), "color_mode", None),
    )


class BiEliteRealEnv:
    def __init__(
        self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool = True,
    ):
        self._config = config
        self._require_head_camera = require_head_camera
        self._layout = layout or BI_ELITE_LAYOUT
        self._go_to_start = go_to_start
        self._robot = None
        self._first_reset = True

    def connect(self):
        from lerobot.robots import make_robot_from_config

        self._robot = make_robot_from_config(self._config)
        validate_bi_elite_cameras(
            self._robot.cameras,
            require_head_camera=self._require_head_camera,
            autodiscover=False,
            layout=self._layout,
        )
        try:
            self._robot.connect(calibrate=False, go_to_start=self._go_to_start)
        except BaseException:
            self._robot.disconnect()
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
        prev_generation = robot.reset_generation
        robot.reset_to_initial_position()
        deadline = time.monotonic() + move_timeout_s
        while robot.reset_generation <= prev_generation or robot.rt_moving:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Robot reset interrupted.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for BiElite CS66 reset after {move_timeout_s:g} s.")
            if stop_event is None:
                time.sleep(min(0.02, remaining))
            else:
                stop_event.wait(min(0.02, remaining))
        status = robot.get_reset_status()
        if status.get("error"):
            raise RuntimeError(f"BiElite CS66 reset failed: {status['error']}")

    def get_observation(self):
        return self._robot.get_observation()

    def send_action(self, action):
        self._robot.send_action(action)

    def close(self):
        if self._robot is not None:
            robot = self._robot
            self._robot = None
            logger.warning("Disconnect returns both BiElite CS66 arms to their home positions before teardown.")
            robot.disconnect()


class BiEliteCS66RTPlatform(RobotPlatform):
    robot_type = "bi_elite_cs66_rt"
    default_recipe = "diagonal-08-taccap"
    layout = BI_ELITE_LAYOUT

    def inspect_recipe(
        self, robot_block: dict, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
    ) -> dict:
        if robot_block.get("type") != self.robot_type:
            raise ValueError(f"Recipe must declare robot.type: {self.robot_type}.")
        control_mode = robot_block.get("control_mode", "cartesian_servo")
        if control_mode != "cartesian_servo":
            raise ValueError(f"{self.robot_type} requires control_mode: cartesian_servo, got {control_mode!r}.")
        if robot_block.get("observe_tcp", True) is not True:
            raise ValueError(f"{self.robot_type} requires observe_tcp: true.")
        if robot_block.get("observe_joints", False) is not False:
            raise ValueError(f"{self.robot_type} requires observe_joints: false for 20D Cartesian policies.")
        if robot_block.get("left_use_gripper") is not True or robot_block.get("right_use_gripper") is not True:
            raise ValueError(f"{self.robot_type} requires both grippers enabled.")
        gripper = robot_block.get("gripper")
        if not isinstance(gripper, dict) or not isinstance(gripper.get("type"), str) or not gripper["type"]:
            raise ValueError("Recipe requires a typed gripper mapping.")
        cameras = robot_block.get("cameras", {})
        if not isinstance(cameras, dict) or not all(isinstance(camera, dict) for camera in cameras.values()):
            raise ValueError("Recipe cameras must be a mapping of camera names to configs.")
        wrists, head = _required_cameras(layout, require_head_camera=require_head_camera)
        validate_camera_mapping(
            cameras,
            required_cameras=wrists,
            head_camera=head,
            autodiscover=gripper.get("auto_discover_cameras") is True,
            color_mode=lambda camera: camera.get("color_mode", "rgb"),
        )
        return robot_block

    def load_robot_config(
        self, robot_block: dict, *, recipe_path=None, require_head_camera: bool = False,
        layout: RobotLayout | None = None, **overrides,
    ):
        block = self.inspect_recipe(robot_block, require_head_camera=require_head_camera, layout=layout)

        import draccus
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
        from lerobot.cameras.xense.configuration_xense import XenseTactileCameraConfig  # noqa: F401
        from lerobot.robots.bi_elite_cs66_rt.config_bi_elite_cs66_rt import (
            BiEliteCS66RTConfig,  # noqa: F401
            BiEliteCS66RTControlMode,
        )
        from lerobot.robots.config import RobotConfig

        config = draccus.decode(RobotConfig, block)
        overrides = {key: value for key, value in overrides.items() if value is not None}
        robot_fields = {field.name for field in fields(config) if field.init}
        gripper_fields = {field.name for field in fields(config.gripper) if field.init}
        unknown = overrides.keys() - robot_fields - gripper_fields
        if unknown:
            raise ValueError(f"Unknown hardware overrides for {self.robot_type}: {', '.join(sorted(unknown))}.")
        robot_overrides = {key: value for key, value in overrides.items() if key in robot_fields}
        gripper_overrides = {key: value for key, value in overrides.items() if key not in robot_fields}
        if gripper_overrides:
            robot_overrides["gripper"] = replace(config.gripper, **gripper_overrides)
        if robot_overrides:
            config = replace(config, **robot_overrides)
        if config.control_mode != BiEliteCS66RTControlMode.CARTESIAN_SERVO:
            raise ValueError(f"{self.robot_type} requires control_mode=cartesian_servo.")
        if not config.observe_tcp or config.left_gripper is None or config.right_gripper is None:
            raise ValueError(f"{self.robot_type} requires observe_tcp=True and both grippers configured.")
        validate_bi_elite_cameras(
            config.cameras,
            require_head_camera=require_head_camera,
            autodiscover=config._autodiscover_cameras,
            layout=layout,
        )
        return config

    def create_real_env(
        self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool | None = None,
    ) -> RobotEnv:
        return BiEliteRealEnv(
            config,
            require_head_camera=require_head_camera,
            layout=layout,
            go_to_start=True if go_to_start is None else go_to_start,
        )
