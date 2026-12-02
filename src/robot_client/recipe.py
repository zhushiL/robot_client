"""Packaged bench recipes and platform-dispatched YAML inspection/loading."""

from importlib.resources import files
from pathlib import Path

import yaml

from .platforms import RobotPlatform, get_platform
from .protocol import RobotLayout

DEFAULT_RECIPE = "forward-04-taccap"


def resolve_recipe_path(recipe=DEFAULT_RECIPE):
    path = Path(recipe).expanduser()
    if isinstance(recipe, Path) or "/" in recipe or path.suffix in (".yaml", ".yml"):
        return path
    return files("robot_client").joinpath("recipes", f"{recipe}.yaml")


def list_packaged_recipes() -> dict[str, list[str]]:
    """Return packaged recipe names grouped by robot.type."""
    grouped: dict[str, list[str]] = {}
    recipes_dir = files("robot_client").joinpath("recipes")
    for entry in sorted(recipes_dir.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith((".yaml", ".yml")):
            continue
        raw = yaml.safe_load(entry.read_text(encoding="utf-8"))
        robot_type = raw.get("robot", {}).get("type") if isinstance(raw, dict) else None
        if isinstance(robot_type, str) and robot_type:
            grouped.setdefault(robot_type, []).append(entry.name.removesuffix(".yaml").removesuffix(".yml"))
    return grouped


def read_recipe_robot_block(path) -> tuple[RobotPlatform, dict]:
    source = resolve_recipe_path(path) if isinstance(path, (str, Path)) else path
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    robot = raw.get("robot") if isinstance(raw, dict) else None
    if not isinstance(robot, dict) or not isinstance(robot.get("type"), str) or not robot["type"]:
        raise ValueError("Recipe must declare a non-empty robot.type.")
    platform = get_platform(robot["type"])
    return platform, robot


def inspect_recipe_yaml(
    path, *, require_head_camera: bool = False, layout: RobotLayout | None = None,
) -> tuple[RobotPlatform, dict]:
    platform, robot = read_recipe_robot_block(path)
    validated = platform.inspect_recipe(robot, require_head_camera=require_head_camera, layout=layout)
    return platform, validated


def load_robot_config(
    path, *, require_head_camera: bool = False, layout: RobotLayout | None = None, **overrides,
):
    source = resolve_recipe_path(path) if isinstance(path, (str, Path)) else path
    platform, robot = read_recipe_robot_block(source)
    return platform.load_robot_config(
        robot,
        recipe_path=source if isinstance(source, Path) else None,
        require_head_camera=require_head_camera,
        layout=layout,
        **overrides,
    )
