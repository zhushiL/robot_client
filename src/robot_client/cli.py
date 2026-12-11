"""Command-line entry point for multi-platform robot policy deployment."""

import argparse
import logging
import math
import os
import signal
import threading
import time

from .executor import create_executor
from .observations import ObservationCollector
from .platforms import get_platform, list_platforms
from .protocol import RobotLayout, action_vector_to_robot_dict, parse_and_validate_metadata
from .recipe import DEFAULT_RECIPE, inspect_recipe_yaml, list_packaged_recipes, load_robot_config, resolve_recipe_path
from .ws_client import PolicyWebsocketClient

logger = logging.getLogger(__name__)


def run_episode(
    env, executor, layout: RobotLayout, *, observations, control_hz, max_steps, stop_event, clock=time.monotonic,
    stale_retry_timeout_s=10.0,
) -> int:
    dispatched = 0
    stale_retry_since = None
    stale_count = 0
    waiting_for_task = False
    period = 1.0 / control_hz
    while not stop_event.is_set() and (max_steps is None or dispatched < max_steps):
        started = clock()
        result = executor.step(observations.latest())
        if stop_event.is_set() or result.reason == "stopped":
            # Capture failures must not look like a successful user-requested stop.
            if not stop_event.is_set():
                observations.check_health()
            break
        observations.check_health()
        if result.reason == "stale_discarded":
            now = clock()
            if stale_retry_since is None:
                stale_retry_since = now
            stale_count += 1
            elapsed = now - stale_retry_since
            if elapsed >= stale_retry_timeout_s:
                latency = "unavailable" if result.last_infer_ms is None else f"{result.last_infer_ms:.1f} ms"
                raise TimeoutError(
                    f"{stale_count} consecutive stale replies over {elapsed:.2f} s (last inference {latency})."
                )
        else:
            stale_retry_since = None
            stale_count = 0
            if result.reason == "waiting_for_task":
                if not waiting_for_task:
                    logger.info("Waiting for a task from the policy console.")
            else:
                action = action_vector_to_robot_dict(result.action_row, layout)
                if stop_event.is_set():
                    break
                env.send_action(action)
                dispatched += 1
            waiting_for_task = result.reason == "waiting_for_task"
        if max_steps is None or dispatched < max_steps:
            stop_event.wait(max(0.0, period - (clock() - started)))
    return dispatched


def _cleanup(executor, ws_client, env, observations=None):
    errors = []
    for name, resource in (("observation capture", observations), ("executor", executor),
                           ("WebSocket", ws_client), ("robot environment", env)):
        if name == "robot environment" and observations is not None and observations.is_running:
            logger.error("Cannot disconnect the device while its observation read is still running.")
            continue
        if resource is not None:
            try:
                resource.close()
            except Exception as exc:
                errors.append(exc)
                logger.error("Failed to close %s: %s", name, exc)
    return errors


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return number


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer")
    return number


def format_platforms_summary() -> str:
    recipes_by_type = list_packaged_recipes()
    lines = []
    for robot_type in list_platforms():
        platform = get_platform(robot_type)
        layout = platform.layout
        recipes = ", ".join(recipes_by_type.get(robot_type, [])) or "(none)"
        wrists = ", ".join(f"{raw} -> {wire}" for raw, wire in layout.image_keys)
        head = f"{layout.head_camera[0]} -> {layout.head_camera[1]}" if layout.head_camera else "(none)"
        lines.append(f"Platform: {robot_type} (layout: {layout.name})")
        lines.append(f"  recipes : {recipes} (default: {platform.default_recipe})")
        lines.append(f"  dim     : {layout.action_dim}, grippers={list(layout.gripper_indices)}")
        lines.append(f"  cameras : {wrists}; head: {head}")
        lines.append("  fields  : " + ", ".join(f"[{idx}] {key}" for idx, key in enumerate(layout.state_action_keys)))
    return "\n".join(lines)


def _build_parser():
    parser = argparse.ArgumentParser(description="Run remote policy inference on a configured robot platform.")
    parser.add_argument(
        "--list-platforms", action="store_true",
        help="Print registered robot platforms, packaged recipes, and their server robot_name layouts, then exit.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8006)
    parser.add_argument(
        "--send-bandwidth-mib", type=_positive_float, default=48.0,
        help="Linux TCP send pacing in MiB/s (default: 48), to limit image transfer bursts.",
    )
    parser.add_argument("--api-key", default=os.environ.get("POLICY_API_KEY"))
    parser.add_argument(
        "--robot-name", default=None,
        help="Optional expected server layout name; defaults to any layout supported by the recipe's platform.",
    )
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=True, help="Use RTC (default: enabled).")
    parser.add_argument("--control-hz", type=_positive_float, default=30.0)
    parser.add_argument("--observation-max-age", type=_positive_float, default=0.1,
                        help="Maximum age in seconds of the latest 30 Hz capture (default: 0.1).")
    parser.add_argument("--dry-run", action="store_true", help="Use synthetic observations and record actions in memory.")
    parser.add_argument("--num-episodes", type=_nonnegative_int, default=1)
    parser.add_argument("--max-steps", type=_nonnegative_int, help="Limit dispatched actions per episode.")
    parser.add_argument("--task", help="Task prompt for a standalone full VLA server.")
    parser.add_argument("--recipe", default=DEFAULT_RECIPE, help="Packaged recipe name or a YAML path.")
    parser.add_argument("--left-robot-sn", help="Override left arm SN (bi_flexiv_rizon4_rt).")
    parser.add_argument("--right-robot-sn", help="Override right arm SN (bi_flexiv_rizon4_rt).")
    parser.add_argument("--left-robot-ip", help="Override left arm IP (bi_elite_cs66_rt).")
    parser.add_argument("--right-robot-ip", help="Override right arm IP (bi_elite_cs66_rt).")
    parser.add_argument("--go-to-start", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--queue-wait-timeout", type=_positive_float, default=10.0)
    parser.add_argument("--recv-timeout", type=_positive_float, default=10.0)
    parser.add_argument("--stale-retry-timeout", type=_positive_float, default=10.0)
    parser.add_argument(
        "--rtc-trigger-remaining", type=_nonnegative_int,
        help="Opt into queue-depth throttling: infer only with this many rows left. "
             "By default, replan from the latest observation whenever inference is idle.",
    )
    parser.add_argument(
        "--rtc-initial-delay-steps", type=_nonnegative_int, default=None,
        help="Initial committed prefix length; defaults to the checkpoint's supported maximum "
             "(bounded by the returned chunk), or 2 for an unconditioned policy.",
    )
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.list_platforms:
        print(format_platforms_summary())
        return 0
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.num_episodes < 1 or (args.max_steps == 0):
        parser.error("--num-episodes and --max-steps must be positive")
    if args.num_episodes > 1 and args.max_steps is None:
        parser.error("--num-episodes greater than 1 requires --max-steps")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stop_event = threading.Event()
    ws_client = executor = env = observations = None

    def stop(_signal, _frame):
        stop_event.set()
        if executor is not None:
            executor.request_stop()

    previous_handler = signal.signal(signal.SIGINT, stop)
    status = 0
    try:
        recipe = resolve_recipe_path(args.recipe)
        platform, _ = inspect_recipe_yaml(recipe)
        ws_client = PolicyWebsocketClient(
            args.host, args.port, args.api_key, recv_timeout=args.recv_timeout,
            send_bandwidth_mib=args.send_bandwidth_mib,
        )
        caps = parse_and_validate_metadata(
            ws_client.metadata,
            layout=platform.layout,
            expected_robot_name=args.robot_name,
            task=args.task,
        )
        requires_head = caps.policy_name == "vla"
        inspect_recipe_yaml(recipe, require_head_camera=requires_head, layout=caps.layout)
        ws_client.reset(caps.robot_name)
        executor = create_executor(
            ws_client, caps, rtc_enabled=args.rtc, control_hz=args.control_hz, task=args.task,
            queue_wait_timeout=args.queue_wait_timeout, trigger_remaining=args.rtc_trigger_remaining,
            initial_delay_steps=args.rtc_initial_delay_steps,
        )
        logger.info(
            "Connected to %s for platform %s (layout %s, server robot %s, %d actions per chunk).",
            caps.policy_name, platform.robot_type, caps.layout.name, caps.robot_name, caps.use_length,
        )
        if not stop_event.is_set():
            if args.dry_run:
                env = platform.create_dry_run_env(caps.layout)
            else:
                config_overrides = {
                    key: value
                    for key, value in (
                        ("left_robot_sn", args.left_robot_sn),
                        ("right_robot_sn", args.right_robot_sn),
                        ("left_robot_ip", args.left_robot_ip),
                        ("right_robot_ip", args.right_robot_ip),
                    )
                    if value is not None
                }
                config = load_robot_config(
                    recipe,
                    require_head_camera=requires_head,
                    layout=caps.layout,
                    **config_overrides,
                )
                env = platform.create_real_env(
                    config,
                    require_head_camera=requires_head,
                    layout=caps.layout,
                    go_to_start=args.go_to_start,
                )
            if not stop_event.is_set():
                env.connect()
        for episode in range(args.num_episodes):
            if stop_event.is_set():
                break
            if episode:
                executor.reset()
            if stop_event.is_set():
                break
            env.reset(stop_event=stop_event)
            observations = ObservationCollector(
                env, caps, max_age_s=args.observation_max_age,
                stop_event=stop_event, on_error=executor.request_stop,
            ).start()
            try:
                count = run_episode(
                    env, executor, caps.layout, observations=observations,
                    control_hz=args.control_hz, max_steps=args.max_steps,
                    stop_event=stop_event, stale_retry_timeout_s=args.stale_retry_timeout,
                )
            finally:
                observations.close()
            observations = None
            logger.info("Episode %d dispatched %d actions.", episode + 1, count)
    except Exception as exc:
        if not (isinstance(exc, InterruptedError) and stop_event.is_set()):
            logger.error("%s", exc)
            status = 1
    finally:
        try:
            if _cleanup(executor, ws_client, env, observations):
                status = 1
        finally:
            signal.signal(signal.SIGINT, previous_handler)
    return status
