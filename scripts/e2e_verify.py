#!/usr/bin/env python3
"""Exercise the WebSocket policy protocol end-to-end without robot or model imports."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from e2e_harness import (  # noqa: E402
    verify_console_task,
    verify_dry_run_cli,
    verify_idle_disconnect,
    verify_reset,
    verify_rtc,
    verify_sync,
    verify_text_error,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true", help="Verify only the wheel-installed CLI and recipe.")
    args = parser.parse_args()
    transport = verify_dry_run_cli()
    print(f"PASS default recipe (bi_flexiv_rizon4_rt / forward-04-taccap / flexiv), dry-run CLI, reset, and native RTC ({transport})")
    if args.installed:
        from robot_client import __file__ as client_path
        from robot_client.recipe import inspect_recipe_yaml, resolve_recipe_path

        assert Path(client_path).resolve().is_relative_to(Path(sys.prefix).resolve()), client_path
        platform, block = inspect_recipe_yaml(resolve_recipe_path())
        assert platform.robot_type == "bi_flexiv_rizon4_rt" and block["left_robot_sn"] == "Rizon4-063774"
        print(f"PASS wheel-installed client and recipe from {Path.cwd()}")
        return
    for name, verify in (
        ("native RTC action sequence (flexiv)", lambda: verify_rtc(robot_name="flexiv")),
        ("native RTC action sequence (rebot)", lambda: verify_rtc(robot_name="rebot")),
        ("native RTC action sequence (elite)", lambda: verify_rtc(robot_name="elite")),
        ("unconditioned RTC action sequence", lambda: verify_rtc(prefix_conditioned=False)),
        ("dry-run CLI (bi_flexiv_rizon4_rt / diagonal-02-taccap)", lambda: verify_dry_run_cli(recipe="diagonal-02-taccap", robot_name="flexiv")),
        ("dry-run CLI (bi_rebot_b601_rt / dm-taccap00-09)", lambda: verify_dry_run_cli(recipe="dm-taccap00-09", robot_name="rebot")),
        ("dry-run CLI (bi_elite_cs66_rt / diagonal-08-taccap)", lambda: verify_dry_run_cli(recipe="diagonal-08-taccap", robot_name="elite")),
        ("reset during inference and worker reuse", verify_reset),
        ("synchronous fallback", verify_sync),
        ("text error with 1011 close", verify_text_error),
        ("idle disconnect", verify_idle_disconnect),
        ("console VLA task readiness and head history", verify_console_task),
    ):
        verify()
        print(f"PASS {name}")


if __name__ == "__main__":
    main()
