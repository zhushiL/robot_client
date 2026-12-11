import numpy as np
import pytest

from e2e_harness import MockPolicy, RunningPolicy, action_chunk, build_server_metadata, observation

from robot_client import cli, msgpack_numpy
from robot_client.observations import ObservationBuffer
from robot_client.platforms import (
    BI_ELITE_LAYOUT,
    BI_FLEXIV_LAYOUT,
    BI_REBOT_LAYOUT,
    PLATFORM_REGISTRY,
    RobotPlatform,
    register_platform,
)
from robot_client.protocol import (
    RobotLayout,
    action_vector_to_robot_dict,
    build_policy_observation,
    parse_and_validate_metadata,
    validate_and_sanitize_action_chunk,
)
from robot_client.ws_client import PolicyProtocolError


def test_observation_and_action_native_layout_flexiv():
    caps = parse_and_validate_metadata(build_server_metadata(MockPolicy()), layout=BI_FLEXIV_LAYOUT)
    raw = observation(3, layout=BI_FLEXIV_LAYOUT)
    payload = build_policy_observation(ObservationBuffer(caps).append(raw, 0.0), caps)
    state = payload["observation.state"]
    assert state.dtype == np.float32
    assert state[0] == pytest.approx(0.4503)
    assert state[3:9].tolist() == [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
    assert state[12:18].tolist() == [0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
    assert state[18:20].tolist() == pytest.approx([0.27, 0.81])
    assert payload["observation.images.left_wrist"][0, 0].tolist() == [3, 70, 121]
    assert payload["observation.images.right_wrist"][0, 0].tolist() == [3, 160, 21]
    raw["left_wrist"][:] = 0
    assert payload["observation.images.left_wrist"][0, 0].tolist() == [3, 70, 121]

    original = action_chunk(2, start=1, grippers=(1.05, -0.08), layout=BI_FLEXIV_LAYOUT)
    original[1, 18:20] = (-0.08, 1.05)
    chunk = validate_and_sanitize_action_chunk(original, use_length=2, layout=BI_FLEXIV_LAYOUT)
    assert chunk.dtype == np.float32 and chunk.flags.c_contiguous
    assert not np.shares_memory(chunk, original)
    assert chunk[:, 18:20].tolist() == [[1.0, 0.0], [0.0, 1.0]]
    action = action_vector_to_robot_dict(chunk[0], BI_FLEXIV_LAYOUT)
    assert tuple(action) == BI_FLEXIV_LAYOUT.state_action_keys
    assert action["left_tcp.x"] == 1.0 and action["left_tcp.r2"] == 1.0 and action["right_tcp.r3"] == -1.0
    assert (action["left_gripper.pos"], action["right_gripper.pos"]) == (1.0, 0.0)
    with pytest.raises(ValueError, match="committed"):
        validate_and_sanitize_action_chunk(
            original, use_length=2, layout=BI_FLEXIV_LAYOUT, expected_prefix=chunk[:1],
        )
    with pytest.raises(ValueError, match="gripper"):
        action_vector_to_robot_dict(original[0], BI_FLEXIV_LAYOUT)


def test_elite_and_rebot_layouts_have_canonical_gripper_and_camera_keys():
    for layout, name, cam0 in (
        (BI_ELITE_LAYOUT, "elite", "observation.images.left_wrist"),
        (BI_REBOT_LAYOUT, "rebot", "observation.images.left_left_wrist"),
    ):
        policy = MockPolicy(robot_name=name, layout=layout)
        caps = parse_and_validate_metadata(build_server_metadata(policy), layout=layout)
        assert caps.layout is layout
        assert layout.head_camera == ("head", "observation.images.head")
        raw = observation(2, layout=layout)
        payload = build_policy_observation(ObservationBuffer(caps).append(raw, 0.0), caps)
        state = payload["observation.state"]
        assert state[9] == pytest.approx(0.27) and state[19] == pytest.approx(0.81)
        assert state[13:19].tolist() == [0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
        assert cam0 in payload

        original = action_chunk(2, start=5, grippers=(1.2, -0.3), layout=layout)
        chunk = validate_and_sanitize_action_chunk(original, use_length=2, layout=layout)
        assert (chunk[0, 9], chunk[0, 19]) == (1.0, 0.0)
        action = action_vector_to_robot_dict(chunk[0], layout)
        assert (action["left_gripper.pos"], action["right_gripper.pos"]) == (1.0, 0.0)
        assert action["left_tcp.x"] == 5.0 and action["right_tcp.r3"] == -1.0


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), 1e45])
def test_reject_nonfinite_actions(bad_value):
    chunk = action_chunk(2).astype(np.float64)
    chunk[1, 0] = bad_value
    with pytest.raises(ValueError, match="non-finite"):
        validate_and_sanitize_action_chunk(chunk, use_length=2, layout=BI_FLEXIV_LAYOUT)


@pytest.mark.parametrize("side", [3, 12])
@pytest.mark.parametrize("rotation", [(0, 0, 0, 0, 1, 0), (1, 0, 0, 2, 0, 0)])
def test_reject_degenerate_rotation(side, rotation):
    chunk = action_chunk(2)
    chunk[1, side:side + 6] = rotation
    with pytest.raises(ValueError, match="Degenerate"):
        validate_and_sanitize_action_chunk(chunk, use_length=2, layout=BI_FLEXIV_LAYOUT)


@pytest.mark.parametrize("field,value", [
    ("robot_name", None), ("robot_name", "  "),
    ("use_length", 0), ("use_length", 9), ("use_length", True),
    ("chunk_ret", False), ("action_output_dim", 21), ("policy_name", "unknown"),
    ("rtc_training_max_delay_steps", 0), ("action_chunk_timebase", "response"),
])
def test_reject_invalid_metadata_for_flexiv(field, value):
    metadata = build_server_metadata(MockPolicy())
    metadata[field] = value
    with pytest.raises(ValueError):
        parse_and_validate_metadata(metadata, layout=BI_FLEXIV_LAYOUT)


def test_metadata_camera_schema_and_expected_robot_override():
    with pytest.raises(ValueError, match="robot_name"):
        build_server_metadata(MockPolicy(robot_name="multi"))
    assert build_server_metadata(MockPolicy(robot_name="multi"), "flexiv")["robot_name"] == "flexiv"
    with pytest.raises(ValueError, match="robot_name"):
        build_server_metadata(MockPolicy(robot_name=None))
    with pytest.raises(ValueError, match="expected"):
        parse_and_validate_metadata(
            build_server_metadata(MockPolicy()),
            layout=BI_FLEXIV_LAYOUT,
            expected_robot_name="elite",
        )
    bad_schema = build_server_metadata(MockPolicy(robot_name="rebot", layout=BI_REBOT_LAYOUT))
    bad_schema["observation_schema"] = {"cameras": ["observation.images.left_left_wrist"]}
    with pytest.raises(ValueError, match="left_left_wrist"):
        parse_and_validate_metadata(bad_schema, layout=BI_FLEXIV_LAYOUT)


def test_incompatible_dim_is_rejected_from_real_handshake():
    small_layout = RobotLayout(
        name="small",
        state_action_keys=("j1", "j2"),
        image_keys=(("wrist", "observation.images.wrist"),),
    )
    policy = MockPolicy(robot_name="small", layout=small_layout)
    with RunningPolicy(policy) as server, server.client() as client:
        with pytest.raises(ValueError, match="20-dimensional"):
            parse_and_validate_metadata(client.metadata, layout=BI_FLEXIV_LAYOUT)
    assert not policy.resets


def test_missing_action_reset_response():
    policy = MockPolicy()
    policy.invalid_reset = True
    with RunningPolicy(policy) as server:
        with server.client() as client, pytest.raises(PolicyProtocolError, match="reset response"):
            client.reset("flexiv")
    assert policy.resets == ["flexiv"]


def test_custom_robot_platform_end_to_end_dry_run(tmp_path):
    custom_layout = RobotLayout(
        name="single_arm_7dof",
        state_action_keys=("j1", "j2", "j3", "j4", "j5", "j6", "gripper"),
        image_keys=(("wrist", "observation.images.wrist"),),
        head_camera=None,
        rotation_6d_slices=(),
        gripper_indices=(6,),
    )

    class CustomPlatform(RobotPlatform):
        robot_type = "custom_single_arm_rt"
        default_recipe = "custom"
        layout = custom_layout

        def inspect_recipe(self, robot_block, *, require_head_camera=False, layout=None):
            assert not require_head_camera
            return robot_block

        def load_robot_config(self, robot_block, *, recipe_path=None, require_head_camera=False, layout=None, **overrides):
            return robot_block

        def create_real_env(self, config, *, require_head_camera=False, layout=None, go_to_start=None):
            raise AssertionError("real env must not be constructed in dry-run")

    recipe_file = tmp_path / "custom_arm.yaml"
    recipe_file.write_text("robot:\n  type: custom_single_arm_rt\n", encoding="utf-8")
    register_platform(CustomPlatform())
    try:
        policy = MockPolicy(length=6, robot_name="single_arm_7dof", layout=custom_layout)
        with RunningPolicy(policy) as server:
            assert server.run_cli("--recipe", str(recipe_file), "--dry-run", "--max-steps", "10") == 0
            assert policy.resets == ["single_arm_7dof"]
            assert all(req["observation.state"].shape == (7,) for req in policy.requests)
            assert all("observation.images.wrist" in req for req in policy.requests)
    finally:
        PLATFORM_REGISTRY.pop("custom_single_arm_rt", None)


@pytest.mark.parametrize("source", ["client", "server"])
def test_vla_history_stride_and_task_gate(source):
    metadata = build_server_metadata(MockPolicy(policy_name="vla"))
    metadata.update(task_source=source, history_memory=3, history_stride=2)
    if source == "client":
        with pytest.raises(ValueError, match="--task"):
            parse_and_validate_metadata(metadata, layout=BI_FLEXIV_LAYOUT, task="  ")
    caps = parse_and_validate_metadata(metadata, layout=BI_FLEXIV_LAYOUT, task="pick")
    history = ObservationBuffer(caps)
    for tick in range(10):
        raw = observation(tick)
        snapshot = history.append(raw, tick / 30)
        raw["head"][:] = 255
        payload = build_policy_observation(snapshot, caps, task="pick")
        clip = payload["observation.images.head"]
        assert clip.dtype == np.uint8 and clip.flags.c_contiguous and clip.shape == (4, 8, 10, 3)
        assert list(clip[:, 0, 0, 0]) == [max(0, tick - offset) for offset in (6, 4, 2, 0)]
        assert (payload.get("task") == "pick") if source == "client" else ("task" not in payload)


def test_zero_history_and_rgb_validation():
    metadata = build_server_metadata(MockPolicy(policy_name="vla"))
    metadata.update(history_memory=0, history_stride=0)
    caps = parse_and_validate_metadata(metadata, layout=BI_FLEXIV_LAYOUT, task="pick")
    history = ObservationBuffer(caps)
    raw = observation()
    snapshot = history.append(raw, 0.0)
    np.testing.assert_array_equal(snapshot.head_frames[0], raw["head"])
    raw["head"] = raw["head"][:, ::2, :]
    with pytest.raises(ValueError, match="RGB"):
        history.append(raw, 1.0)
    raw["head"] = observation()["head"].astype(np.float32)
    with pytest.raises(ValueError, match="RGB"):
        history.append(raw, 1.0)


def test_msgpack_codec_roundtrip_and_safety():
    original = {"img": observation()["head"][:, ::2, :], "scalar": np.float32(0.25)}
    result = msgpack_numpy.unpackb(msgpack_numpy.Packer().pack(original))
    np.testing.assert_array_equal(result["img"], original["img"])
    assert result["img"].flags.writeable and isinstance(result["scalar"], np.float32)
    with pytest.raises(ValueError, match="Unsupported"):
        msgpack_numpy.packb(np.asarray([None], dtype=object))


@pytest.mark.parametrize("recipe_name,expected_type,layout_name", [
    ("forward-04-taccap", "bi_flexiv_rizon4_rt", "flexiv"),
    ("diagonal-02-taccap", "bi_flexiv_rizon4_rt", "flexiv"),
    ("dm-taccap00-09", "bi_rebot_b601_rt", "rebot"),
    ("diagonal-08-taccap", "bi_elite_cs66_rt", "elite"),
])
def test_packaged_platform_recipes_and_canonical_layouts(recipe_name, expected_type, layout_name):
    from robot_client.recipe import inspect_recipe_yaml, resolve_recipe_path

    platform, _ = inspect_recipe_yaml(resolve_recipe_path(recipe_name), require_head_camera=True)
    assert platform.robot_type == expected_type
    assert platform.layout.name == layout_name
    assert platform.layout.head_camera == ("head", "observation.images.head")
    caps = parse_and_validate_metadata(
        build_server_metadata(MockPolicy(robot_name=layout_name, layout=platform.layout)),
        layout=platform.layout,
    )
    raw = observation(4, layout=platform.layout)
    payload = build_policy_observation(ObservationBuffer(caps).append(raw, 0.0), caps)
    assert payload["observation.state"].shape == (20,)
    for _, wire_key in platform.layout.image_keys:
        assert wire_key in payload and payload[wire_key].dtype == np.uint8


def test_list_platforms_cli_prints_canonical_mapping(capsys):
    assert cli.main(["--list-platforms"]) == 0
    out = capsys.readouterr().out
    assert "bi_flexiv_rizon4_rt (layout: flexiv)" in out
    assert "diagonal-02-taccap, forward-04-taccap" in out
    assert "bi_rebot_b601_rt (layout: rebot)" in out and "dm-taccap00-09" in out
    assert "bi_elite_cs66_rt (layout: elite)" in out and "diagonal-08-taccap" in out
    assert "head -> observation.images.head" in out
