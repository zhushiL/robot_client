from e2e_harness import (
    verify_console_task,
    verify_dry_run_cli,
    verify_idle_disconnect,
    verify_reset,
    verify_rtc,
    verify_sync,
    verify_text_error,
)


def test_native_rtc_flexiv_layout():
    verify_rtc(robot_name="flexiv")


def test_native_rtc_rebot_layout():
    verify_rtc(robot_name="rebot")


def test_native_rtc_elite_layout():
    verify_rtc(robot_name="elite")


def test_unconditioned_rtc_action_sequence():
    verify_rtc(prefix_conditioned=False)


def test_mid_inference_reset_and_reuse_worker():
    verify_reset()


def test_synchronous_fallback():
    verify_sync()


def test_text_error_frame_and_1011_close():
    verify_text_error()


def test_idle_peer_close_stops_cached_actions():
    verify_idle_disconnect()


def test_console_vla_task_ready_and_history():
    verify_console_task()


def test_dry_run_cli_default_recipe_and_rtc():
    verify_dry_run_cli()


def test_dry_run_cli_flexiv_diagonal_02():
    verify_dry_run_cli(recipe="diagonal-02-taccap", robot_name="flexiv")


def test_dry_run_cli_rebot_b601():
    verify_dry_run_cli(recipe="dm-taccap00-09", robot_name="rebot")


def test_dry_run_cli_elite_cs66():
    verify_dry_run_cli(recipe="diagonal-08-taccap", robot_name="elite")
