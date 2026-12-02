"""Registry of supported robot platforms."""

from .base import DryRunRobotEnv, RobotEnv, RobotPlatform
from .bi_elite_cs66_rt import BI_ELITE_LAYOUT, BiEliteCS66RTPlatform, BiEliteRealEnv
from .bi_flexiv_rizon4_rt import BI_FLEXIV_LAYOUT, BiFlexivRealEnv, BiFlexivRizon4RTPlatform
from .bi_rebot_b601_rt import BI_REBOT_LAYOUT, BiRebotB601RTPlatform, BiRebotRealEnv

PLATFORM_REGISTRY: dict[str, RobotPlatform] = {}


def register_platform(platform: RobotPlatform) -> RobotPlatform:
    PLATFORM_REGISTRY[platform.robot_type] = platform
    return platform


def get_platform(robot_type: str) -> RobotPlatform:
    try:
        return PLATFORM_REGISTRY[robot_type]
    except KeyError as exc:
        available = ", ".join(sorted(PLATFORM_REGISTRY))
        raise ValueError(f"Unsupported robot platform {robot_type!r} (registered: {available}).") from exc


def list_platforms() -> tuple[str, ...]:
    return tuple(sorted(PLATFORM_REGISTRY))


register_platform(BiFlexivRizon4RTPlatform())
register_platform(BiRebotB601RTPlatform())
register_platform(BiEliteCS66RTPlatform())

__all__ = [
    "BI_ELITE_LAYOUT",
    "BI_FLEXIV_LAYOUT",
    "BI_REBOT_LAYOUT",
    "BiEliteCS66RTPlatform",
    "BiEliteRealEnv",
    "BiFlexivRealEnv",
    "BiFlexivRizon4RTPlatform",
    "BiRebotB601RTPlatform",
    "BiRebotRealEnv",
    "DryRunRobotEnv",
    "PLATFORM_REGISTRY",
    "RobotEnv",
    "RobotPlatform",
    "get_platform",
    "list_platforms",
    "register_platform",
]
