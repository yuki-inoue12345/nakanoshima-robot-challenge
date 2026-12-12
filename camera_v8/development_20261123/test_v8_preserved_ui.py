"""Hardware-free V7-layout V8 UI routing tests."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import ui_v7_compat as compat

from v8_ui_routes import (
    V8RoutingError, build_live_search_command, choose_photo_preview_mode,
)

HERE = Path(__file__).resolve().parent


class V8UISafetyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            'input_mode': 'camera',
            'person_arrival_topic': '/person_area_arrived',
            'person_done_topic': '/person_search_done',
            'person_detail_topic': '/person_search_done_detail',
            'targets': [{'target_id': 'target_A', 'target_upper_color': 'white'}],
        }

    def test_ros_engine_only(self):
        cmd = build_live_search_command('/python', '/v8_engine.py', self.cfg,
                                        ['--search_duration_sec', '20'],
                                        ['--process_every', '5'])
        self.assertEqual(cmd[:3], ['/python', '/v8_engine.py', '--person-search-server'])
        self.assertIn('--raw_image_topic', cmd)
        self.assertIn('/koko/person_search/raw_image', cmd)
        self.assertNotIn('--record_run_video', cmd)
        self.assertNotIn('--camera_device', cmd)
        self.assertNotIn('--camera_index', cmd)

    def test_video_mode_cannot_enter_live_server(self):
        self.cfg['input_mode'] = 'video'
        with self.assertRaises(V8RoutingError):
            build_live_search_command('python', 'engine', self.cfg, [], [])

    def test_bad_targets_fail_closed(self):
        self.cfg['targets'] = []
        with self.assertRaises(V8RoutingError):
            build_live_search_command('python', 'engine', self.cfg, [], [])

    def test_direct_camera_args_fail_closed(self):
        with self.assertRaises(V8RoutingError):
            build_live_search_command('python', 'engine', self.cfg,
                                      ['--camera_device', '/dev/video0'], [])

    def test_shared_owner_prevents_double_open(self):
        self.assertEqual(choose_photo_preview_mode(True, True), 'ros_shared')
        self.assertEqual(choose_photo_preview_mode(True, False), 'ros_shared')
        with self.assertRaises(V8RoutingError):
            choose_photo_preview_mode(False, True)
        self.assertEqual(choose_photo_preview_mode(False, False), 'standalone')

    def test_shared_preview_does_not_open_camera_or_drive(self):
        src = (HERE / 'v8_shared_photo_preview.py').read_text(encoding='utf-8')
        ast.parse(src)
        for forbidden in ('VideoCapture(', 'VideoWriter(', '/cmd_vel', '/navigate_to_pose'):
            self.assertNotIn(forbidden, src)

    def test_preserved_ui_is_loaded_read_only(self):
        src = (HERE / 'ui_v7_compat.py').read_text(encoding='utf-8')
        ast.parse(src)
        self.assertIn("EXPECTED_V7_SHA256 = '720a2968563cf58b0a972f9034dc10747b430582ef12c6f9af2b41c7cfaf2ee9'", src)
        self.assertIn('class CameraV8PreservedUI(v7.Milestone2TargetUI)', src)
        self.assertNotIn('VideoCapture(', src)
        self.assertNotIn('VideoWriter(', src)

    def test_result_notices_use_top_level_status_and_replace_the_whole_label(self):
        app = compat.CameraV8PreservedUI.__new__(compat.CameraV8PreservedUI)
        app.stop_requested = False
        app.stop_notice_until = 0.0
        app.log = Mock()
        app.update_mission_status_from_detail = Mock()
        label = Mock(spec=compat.v7.tk.Label)
        app.notice_window = Mock()
        app.notice_window.winfo_children.return_value = [label]
        cases = (
            ('NOT_FOUND_OR_NOT_FRONT', True, '撮影！', 'error'),
            ('FOUND_FRONT_PHOTO', True, 'MS2成功', 'done'),
            ('ERROR_BUSY_CONFLICT', True, 'エラー', 'error'),
            ('ERROR', True, 'エラー', 'error'),
            ('BUSY', False, None, None),
        )
        with patch.object(compat.v7.Milestone2TargetUI, 'show_capture_notice') as parent:
            for status, terminal, message, kind in cases:
                with self.subTest(status=status):
                    parent.reset_mock()
                    label.reset_mock()
                    record = {'status': status, 'terminal': terminal,
                              'status_before_busy_conflict': 'NOT_FOUND_OR_NOT_FRONT',
                              'target_A': {'status': 'FOUND_FRONT_PHOTO'}}
                    app.handle_log_line('mission_detail:' + json.dumps(record))
                    app.update_mission_status_from_detail.assert_called_with(record)
                    if message is None:
                        parent.assert_not_called()
                    else:
                        parent.assert_called_once_with(message, kind=kind, duration_ms=1800)
                    if message == '撮影！':
                        label.configure.assert_called_once_with(text='⚠撮影！')
                        app.notice_window.title.assert_called_once_with('⚠撮影！')
                    else:
                        label.configure.assert_not_called()

            parent.reset_mock()
            app.handle_log_line('old evidence: NOT_FOUND_OR_NOT_FRONT')
            app.handle_log_line('found: False / decision: not_found / score: None')
            parent.assert_not_called()
            app.handle_log_line('found: False / decision: not_found / score: None'
                                ' / status: NOT_FOUND / stop_reason: EXTERNAL_STOP_REQUESTED')
            parent.assert_called_once_with('停止', kind='camera', duration_ms=900)

    def test_actual_worker_state_is_published_for_ar_ui_only(self):
        src = (HERE / 'daikoudai_v8.py').read_text(encoding='utf-8')
        ast.parse(src)
        self.assertIn('"/koko/person_search/active"', src)
        self.assertIn('self.publish_search_active(True)', src)
        self.assertIn('self.publish_search_active(False)', src)
        start = src.index('self.publish_search_active(True)')
        admission = src.rindex('pause_for_search()', 0, start)
        self.assertLess(admission, start)


if __name__ == '__main__':
    unittest.main()
