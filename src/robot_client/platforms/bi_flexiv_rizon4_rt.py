"""BiFlexiv Rizon4 RT platform adapter."""

from dataclasses import fields, replace
import logging
import time

from ..protocol import RobotLayout
from .base import LEFT_TCP_KEYS, RIGHT_TCP_KEYS, RobotEnv, RobotPlatform, validate_camera_mapping

logger = logging.getLogger(__name__)

# Native BiFlexivRizon4RT feature order (use_force=False):
# left TCP [0:9], right TCP [9:18], left gripper [18], right gripper [19].
BI_FLEXIV_LAYOUT = RobotLayout(
    name="flexiv",
    state_action_keys=(*LEFT_TCP_KEYS, *RIGHT_TCP_KEYS, "left_gripper.pos", "right_gripper.pos"),
    image_keys=(
        ("left_wrist", "observation.images.left_wrist"),
        ("right_wrist", "observation.images.right_wrist"),
    ),
    head_camera=("head", "observation.images.head"),
    rotation_6d_slices=((3, 9), (12, 18)),
    gripper_indices=(18, 19),
)


def _required_cameras(layout: RobotLayout | None, *, require_head_camera: bool) -> tuple[tuple[str, ...], str | None]:
    active = layout or BI_FLEXIV_LAYOUT
    head = active.head_raw_key if require_head_camera else None
    return active.required_cameras, head


def validate_bi_flexiv_cameras(
    config, *, require_head_camera: bool, autodiscover: bool, layout: RobotLayout | None = None,
):
    wrists, head = _required_cameras(layout, require_head_camera=require_head_camera)
    validate_camera_mapping(
        config.cameras,
        required_cameras=wrists,
        head_camera=head,
        autodiscover=autodiscover,
        color_mode=lambda camera: getattr(camera, "color_mode", None),
    )


class BiFlexivRealEnv:
    def __init__(self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None):
        self._config = config
        self._require_head_camera = require_head_camera
        self._layout = layout or BI_FLEXIV_LAYOUT
        self._robot = None
        self._connected = False

    def connect(self):
        from lerobot.robots import make_robot_from_config

        self._robot = make_robot_from_config(self._config)
        validate_bi_flexiv_cameras(
            self._robot.config,
            require_head_camera=self._require_head_camera,
            autodiscover=False,
            layout=self._layout,
        )
        self._robot.connect()
        self._connected = True

    def _arm_moving(self, side: str) -> bool:
        return getattr(self._robot, f"_{side}_cc").is_moving()

    def reset(self, stop_event=None, start_timeout_s=1.0, move_timeout_s=15.0):
        robot = self._robot
        if robot.rt_moving:
            raise RuntimeError("Cannot start robot reset while an arm is already moving.")
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Robot reset interrupted.")
        if not robot.config.go_to_start:
            robot.reset_to_initial_position()
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Robot reset interrupted.")
            if not robot.left_rt_running or not robot.right_rt_running or robot.rt_moving:
                raise RuntimeError("Blocking reset did not leave both RT arms running and idle.")
            return

        if (not robot.left_rt_running or not robot.right_rt_running
                or robot._left_cc is None or robot._right_cc is None):
            raise RuntimeError("Asynchronous reset requires both RT arms running.")
        robot.reset_to_initial_position()

        def wait_for(check, timeout, poll, description):
            deadline = time.monotonic() + timeout
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("Robot reset interrupted.")
                if check():
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for both arms to {description}.")
                if stop_event is None:
                    time.sleep(min(poll, remaining))
                else:
                    stop_event.wait(min(poll, remaining))

        left_started = right_started = False

        def both_started():
            nonlocal left_started, right_started
            left_started |= self._arm_moving("left")
            right_started |= self._arm_moving("right")
            return left_started and right_started

        wait_for(both_started, start_timeout_s, 0.005, "start their reset trajectories")
        wait_for(
            lambda: not (self._arm_moving("left") | self._arm_moving("right")),
            move_timeout_s, 0.020, "finish their reset trajectories",
        )

    def get_observation(self):
        return self._robot.get_observation()

    def send_action(self, action):
        self._robot.send_action(action)

    def close(self):
        if self._connected:
            self._connected = False
            logger.warning("Disconnect opens both grippers and moves both arms to their home positions via MoveJ.")
            self._robot.disconnect()


class BiFlexivRizon4RTPlatform(RobotPlatform):
    robot_type = "bi_flexiv_rizon4_rt"
    default_recipe = "forward-04-taccap"
    layout = BI_FLEXIV_LAYOUT

    def inspect_recipe(
        self, robot_block: dict, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
    ) -> dict:
        if robot_block.get("type") != self.robot_type:
            raise ValueError(f"Recipe must declare robot.type: {self.robot_type}.")
        if robot_block.get("use_force") is not False:
            raise ValueError(f"{self.robot_type} requires use_force: false.")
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
        from lerobot.robots.config import RobotConfig
        from lerobot.robots.bi_flexiv_rizon4_rt.config_bi_flexiv_rizon4_rt import BiFlexivRizon4RTConfig  # noqa: F401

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
        if config.use_force is not False or config.left_gripper is None or config.right_gripper is None:
            raise ValueError(f"{self.robot_type} requires force observations disabled and both grippers configured.")
        validate_bi_flexiv_cameras(
            config,
            require_head_camera=require_head_camera,
            autodiscover=config._autodiscover_cameras,
            layout=layout,
        )
        return config

    def create_real_env(
        self, config, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
        go_to_start: bool | None = None,
    ) -> RobotEnv:
        if go_to_start is not None:
            config = replace(config, go_to_start=go_to_start)
        return BiFlexivRealEnv(config, require_head_camera=require_head_camera, layout=layout)
