"""Static safety contracts for the planning-only package."""

from pathlib import Path


PACKAGE = Path(__file__).parents[1]


def test_launch_remaps_internal_plan_and_uses_reference_topic():
    """Keep every generated plan away from the control plan topic."""
    launch = (PACKAGE / 'launch' / 'reference_planner.launch.py').read_text()

    assert "('plan', 'planner_internal_plan')" in launch
    assert (
        "DeclareLaunchArgument('reference_path_topic', default_value='/ar/reference_path')"
        in launch
    )
    assert "'reference_path_state_topic', default_value='/ar/reference_path_state'" in launch
    assert "package='nav2_controller'" not in launch
    assert "package='nav2_bt_navigator'" not in launch
    assert "DeclareLaunchArgument('map', default_value='')" in launch
    assert "default_value='/costmap_filter_info'" in launch
    assert "default_value='/keepout_filter_mask'" in launch
    assert "package='nav2_map_server'" not in launch


def test_request_node_uses_only_compute_path_action():
    """Prevent control actions and velocity outputs entering this package."""
    source = (PACKAGE / 'ar_reference_planner' / 'request_node.py').read_text()

    assert 'ComputePathThroughPoses' in source
    assert 'NavigateToPose' not in source
    assert 'NavigateThroughPoses' not in source
    assert 'cmd_vel' not in source
    assert "self._invalidate('startup_no_reference_path')" in source
    assert 'GetState' in source
    assert 'State.PRIMARY_STATE_ACTIVE' in source
    assert 'KeepoutReadinessGate' in source
    assert 'keepout_not_ready' in source


def test_reference_request_timeout_covers_measured_field_latency():
    """
    Keep the launch and node defaults above the 2026-11-28 3.08 s max.

    This is a configuration regression guard, not a relaxation of the
    request lifecycle: the request node still cancels and waits for a
    terminal action result after this finite deadline.
    """
    launch = (PACKAGE / 'launch' / 'reference_planner.launch.py').read_text()
    source = (PACKAGE / 'ar_reference_planner' / 'request_node.py').read_text()

    assert (
        "DeclareLaunchArgument('result_timeout_sec', default_value='4.0')"
        in launch
    )
    assert "self.declare_parameter('result_timeout_sec', 4.0)" in source


def test_production_topics_are_absolute_for_shared_inputs():
    """Use root shared sensor topics even below the reference namespace."""
    config = (PACKAGE / 'config' / 'reference_planner.yaml').read_text()

    assert 'map_topic: /map' in config
    assert 'topic: /scan3' in config
    assert 'topic: /hokuyo_scan' in config
    assert 'filters:' not in config


def test_required_reference_process_exits_end_the_isolated_launch():
    """Register shutdown handlers before starting all three owned nodes."""
    import ast

    source = (PACKAGE / 'launch' / 'reference_planner.launch.py').read_text()
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    helper = functions['_shutdown_on_critical_exit']
    calls = [node for node in ast.walk(helper) if isinstance(node, ast.Call)]
    names = {node.func.id for node in calls if isinstance(node.func, ast.Name)}
    assert {'RegisterEventHandler', 'OnProcessExit', 'EmitEvent', 'Shutdown'} <= names
    handler = next(node for node in calls if isinstance(node.func, ast.Name)
                   and node.func.id == 'OnProcessExit')
    target = next(kw.value for kw in handler.keywords if kw.arg == 'target_action')
    assert isinstance(target, ast.Name) and target.id == 'node'
    on_exit = next(kw.value for kw in handler.keywords if kw.arg == 'on_exit')
    assert isinstance(on_exit, ast.List) and len(on_exit.elts) == 1
    event = on_exit.elts[0]
    assert isinstance(event, ast.Call) and event.func.id == 'EmitEvent'
    shutdown = next(kw.value for kw in event.keywords if kw.arg == 'event')
    assert isinstance(shutdown, ast.Call) and shutdown.func.id == 'Shutdown'
    result = functions['generate_launch_description'].body[-1]
    assert isinstance(result, ast.Return)
    actions = result.value.args[0].elts
    registrations = {
        action.args[0].id: index
        for index, action in enumerate(actions)
        if isinstance(action, ast.Call) and isinstance(action.func, ast.Name)
        and action.func.id == '_shutdown_on_critical_exit'
    }
    starts = {action.id: index for index, action in enumerate(actions)
              if isinstance(action, ast.Name)}
    assert set(registrations) == {'planner', 'lifecycle', 'requester'}
    assert max(registrations.values()) < min(starts[name] for name in registrations)
