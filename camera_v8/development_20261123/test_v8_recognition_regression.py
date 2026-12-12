"""Hardware-free regressions for the 2026-12-12 Camera V8 observations."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
V7_DIR = HERE.parents[1] / "camera_v7" / "development_20261019"
if str(V7_DIR) not in sys.path:
    sys.path.insert(0, str(V7_DIR))

ultralytics = types.ModuleType("ultralytics")
ultralytics.YOLO = object
with mock.patch.dict(sys.modules, {"ultralytics": ultralytics}):
    import person_search_vlm_milestone2_v7 as ms2
    import person_search_vlm_v3_9_7_final_wait_reduce_v3 as base


TARGET = {
    "subject_type": "mannequin",
    "upper_color": "white",
    "upper_secondary_color": "navy",
    "upper_pattern": "striped",
    "upper_type": "sweater",
    "lower_color": "blue",
    "lower_pattern": "solid",
    "lower_type": "skirt",
    "target_item": "unspecified",
}

FIRST_RAW_TEXT = json.dumps(
    {
        "person": {
            "apparent_age": {"value": "adult", "confidence": "high"},
            "apparent_gender": {"value": "female", "confidence": "high"},
            "hair": {"value": "long", "confidence": "medium"},
        },
        "head": {"headwear_type": {"value": "none", "confidence": "high"}},
        "par_attributes": {
            "upper_color": {"value": "beige", "confidence": "high"},
            "upper_secondary_color": {"value": "white", "confidence": "high"},
            "upper_pattern": {"value": "striped", "confidence": "high"},
            "upper_type": {"value": "sweatshirt", "confidence": "medium"},
            "upper_type_features": {
                "has_collar": {"value": False, "confidence": "high"},
                "has_front_buttons": {"value": False, "confidence": "high"},
                "has_round_neck": {"value": True, "confidence": "high"},
                "is_sleeveless_outer": {"value": False, "confidence": "high"},
                "visible_inner_sleeves": {"value": False, "confidence": "low"},
            },
            "lower_color": {"value": "blue", "confidence": "high"},
            "lower_secondary_color": {"value": "white", "confidence": "medium"},
            "lower_pattern": {"value": "solid", "confidence": "high"},
            "lower_type": {"value": "skirt", "confidence": "high"},
        },
        "visibility": {"body_visible": "full_body"},
    }
)

SECOND_RAW_TEXT = json.dumps(
    {
        "person": {
            "apparent_age": {"value": "adult", "confidence": "high"},
            "apparent_gender": {"value": "female", "confidence": "high"},
            "hair": {"value": "long", "confidence": "medium"},
        },
        "head": {"headwear_type": {"value": "none", "confidence": "high"}},
        "par_attributes": {
            "upper_color": {"value": "white", "confidence": "high"},
            "upper_secondary_color": {"value": "black", "confidence": "high"},
            "upper_pattern": {"value": "striped", "confidence": "high"},
            "upper_type": {"value": "t-shirt", "confidence": "high"},
            "upper_type_features": {
                "has_collar": False,
                "has_front_buttons": False,
                "has_round_neck": True,
                "is_sleeveless_outer": False,
                "visible_inner_sleeves": False,
            },
            "lower_color": {"value": "dark-blue", "confidence": "high"},
            "lower_secondary_color": {"value": "black", "confidence": "medium"},
            "lower_pattern": {"value": "solid", "confidence": "low"},
            "lower_type": {"value": "skirt", "confidence": "high"},
        },
        "visibility": {"body_visible": "full_body"},
    }
)


class V8RecognitionRegressionTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            enable_distinct_target_rescue=True,
            accepted_candidate_min_quality=0.45,
            max_person_vlm_calls_per_memory=2,
            decision_accept="candidate",
            person_vlm_retry_interval_sec=2.0,
            person_vlm_retry_min_quality_gain=0.08,
            high_quality_send_threshold=0.55,
        )

    def normalize_and_match(self, raw_text):
        raw = json.loads(raw_text)
        normalized = base.normalize_person_json(copy.deepcopy(raw))
        return raw, normalized, ms2.build_match_json_ms2(TARGET, normalized, None)

    def candidate(self, person_result, match):
        return {
            "person_result": person_result,
            "items_result": None,
            "match": match,
            "crop_quality_score": 0.579,
            "crop_quality_detail": {
                "area_ratio": 0.0893,
                "height_ratio": 0.6646,
            },
            "person_evidence_provenance": {
                "source": "person_vlm",
                "heuristic_only": False,
            },
            "vlm_evaluations": {"person": ms2.VLM_EVAL_OK},
        }

    def test_first_saved_raw_response_stays_at_0642(self):
        _, _, match = self.normalize_and_match(FIRST_RAW_TEXT)
        self.assertEqual(0.642, match["final_score"])
        self.assertEqual("weak_candidate", match["decision"])
        self.assertIn(
            "high_confidence_contradiction:upper_color",
            match["evidence_gate_reasons"],
        )

    def test_dark_blue_variants_preserve_confidence_and_score_0877(self):
        for value in ("dark-blue", "dark_blue", "dark blue", "darkblue"):
            with self.subTest(value=value):
                self.assertEqual("navy", base.normalize_token(value))

        raw, normalized, match = self.normalize_and_match(SECOND_RAW_TEXT)
        self.assertEqual("dark-blue", raw["par_attributes"]["lower_color"]["value"])
        self.assertEqual(
            {"value": "navy", "confidence": "high"},
            normalized["par_attributes"]["lower_color"],
        )
        self.assertEqual((0.65, "blue_family"), ms2.color_similarity("blue", "navy"))
        self.assertEqual(0.877, match["final_score"])
        self.assertEqual("strong_candidate", match["decision"])
        self.assertEqual([], match["evidence_gate_reasons"])

    def eligible_missing_lower_candidate(self):
        _, person_result, _ = self.normalize_and_match(SECOND_RAW_TEXT)
        person_result["par_attributes"]["lower_color"] = {
            "value": "unknown",
            "confidence": "low",
        }
        match = ms2.build_match_json_ms2(TARGET, person_result, None)
        candidate = self.candidate(person_result, match)
        policy = ms2.distinct_target_rescue_policy(candidate, TARGET, self.args)
        self.assertTrue(policy["eligible"])
        return candidate, policy

    def test_one_supplemental_rescue_is_allowed_after_two_normal_calls(self):
        candidate, policy = self.eligible_missing_lower_candidate()
        memory = {
            "person_vlm_call_count": 2,
            "decision": "weak_candidate",
            "pending_distinct_rescue": ms2.build_distinct_target_rescue_context(
                candidate, policy
            ),
        }
        self.assertEqual(
            (True, "distinct_target_rescue_after_normal_limit"),
            ms2.should_allow_person_vlm_attempt(memory, self.args, 10.0),
        )

        ms2.record_person_vlm_attempt(
            memory, {"distinct_target_rescue": {"attempted": True}}
        )
        self.assertEqual(2, memory["person_vlm_call_count"])
        self.assertEqual(1, memory["distinct_rescue_vlm_call_count"])
        self.assertEqual(
            (False, "max_per_memory_2"),
            ms2.should_allow_person_vlm_attempt(memory, self.args, 10.0),
        )

    def test_rescue_never_bypasses_contradiction_or_search_total_limit(self):
        candidate, policy = self.eligible_missing_lower_candidate()
        context = ms2.build_distinct_target_rescue_context(candidate, policy)
        context["policy"]["evidence_gate_reasons"].append(
            "high_confidence_contradiction:lower_type"
        )
        memory = {
            "person_vlm_call_count": 2,
            "decision": "weak_candidate",
            "pending_distinct_rescue": context,
        }
        self.assertEqual(
            (False, "max_per_memory_2"),
            ms2.should_allow_person_vlm_attempt(memory, self.args, 10.0),
        )
        self.assertFalse(ms2.call_budget_available(6, 6))

    def test_rescue_requires_same_memory_pending_context_and_enabled_policy(self):
        memory = {"person_vlm_call_count": 2, "decision": "weak_candidate"}
        self.assertEqual(
            (False, "max_per_memory_2"),
            ms2.should_allow_person_vlm_attempt(memory, self.args, 10.0),
        )
        candidate, policy = self.eligible_missing_lower_candidate()
        memory["pending_distinct_rescue"] = ms2.build_distinct_target_rescue_context(
            candidate, policy
        )
        memory["distinct_rescue_attempted"] = True
        self.assertEqual(
            (False, "max_per_memory_2"),
            ms2.should_allow_person_vlm_attempt(memory, self.args, 10.0),
        )
        memory["distinct_rescue_attempted"] = False
        disabled = SimpleNamespace(**vars(self.args))
        disabled.enable_distinct_target_rescue = False
        self.assertEqual(
            (False, "max_per_memory_2"),
            ms2.should_allow_person_vlm_attempt(memory, disabled, 10.0),
        )

    def test_rescue_uses_existing_remaining_time_timeout(self):
        with mock.patch.object(ms2.time, "monotonic", return_value=100.0):
            self.assertEqual(0.75, ms2.vlm_timeout_with_deadline(6, 100.75))
            with self.assertRaises(ms2.SearchDeadlineReached):
                ms2.vlm_timeout_with_deadline(6, 100.0)

    def test_supplemental_rescue_can_clear_only_missing_lower_type(self):
        _, person_result, _ = self.normalize_and_match(SECOND_RAW_TEXT)
        par = person_result["par_attributes"]
        par["lower_color"] = {"value": "blue", "confidence": "high"}
        par["lower_pattern"] = {"value": "solid", "confidence": "high"}
        par["lower_type"] = {"value": "unknown", "confidence": "low"}
        before = ms2.build_match_json_ms2(TARGET, person_result, None)
        primary = self.candidate(person_result, before)
        policy = ms2.distinct_target_rescue_policy(primary, TARGET, self.args)
        self.assertTrue(policy["eligible"])

        compact = {
            "raw_text": json.dumps(
                {
                    "lower_visible": {"value": "full", "confidence": "high"},
                    "lower_color": {"value": "blue", "confidence": "high"},
                    "lower_pattern": {"value": "solid", "confidence": "high"},
                    "lower_type": {"value": "skirt", "confidence": "high"},
                }
            )
        }
        merged, gate, _ = ms2.integrate_compact_lower_rescue(
            primary_candidate=primary,
            raw_rescue_result=compact,
            target=TARGET,
            args=self.args,
        )
        after = ms2.build_match_json_ms2(
            TARGET, merged, None, lower_rescue_gate=gate
        )
        rescued = self.candidate(merged, after)
        rescued["lower_rescue_gate"] = gate
        self.assertEqual(0.869, before["final_score"])
        self.assertEqual(["lower_evidence_missing:lower_type"], before["evidence_gate_reasons"])
        self.assertTrue(gate["accepted"])
        self.assertEqual("strong_candidate", after["decision"])
        self.assertEqual([], after["evidence_gate_reasons"])
        self.assertEqual(
            (True, []),
            ms2.accepted_candidate_reliability_ok(rescued, TARGET, self.args),
        )

    def test_malformed_required_vlm_response_is_never_operationally_accepted(self):
        state = ms2.classify_vlm_evaluation(
            {"error": "JSON_DECODE_ERROR", "raw_text": "not json"},
            required=True,
        )
        self.assertEqual(ms2.VLM_EVAL_REQUIRED_FAILURE, state)
        self.assertTrue(
            ms2.candidate_required_vlm_failures(
                {"vlm_evaluations": {"person": state}}
            )
        )


class SearchLoopBudgetAndDeadlineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = ms2.build_parser().parse_args([])
        for key, value in TARGET.items():
            name = key if key in {"subject_type", "target_item"} else f"target_{key}"
            setattr(self.args, name, value)
        self.args.out_dir = str(self.root)
        self.args.process_every = 1
        self.args.show_search_window = False
        self.args.search_duration_sec = 20
        self.args.enable_mannequin_full_frame_fallback = False
        self.calls = []
        self.clock = 100.0

    def run_search(self, tracks, respond):
        frame = np.full((480, 640, 3), 240, dtype=np.uint8)

        def read():
            self.clock += 0.25
            return True, frame.copy()

        def detect(*_):
            return [{"track_id": track, "track_id_is_real": True,
                     "bbox": (220, 45, 420, 440), "conf": 0.95}
                    for track in tracks(self.clock - 100)]

        def transport(*, kind, image_path, timeout_sec, **_):
            parts = image_path.stem.split("_track")
            track = int(parts[1].split("_")[0]) if len(parts) == 2 else None
            self.calls.append((kind, track, self.clock - 100, timeout_sec))
            return respond(kind, track)

        reader = SimpleNamespace(read=read, get=lambda _: 30, release=mock.Mock())
        clock = SimpleNamespace(monotonic=lambda: self.clock,
                                perf_counter=time.perf_counter, sleep=time.sleep)
        with (
            mock.patch.object(ms2, "time", clock),
            mock.patch.object(base, "YOLO"),
            mock.patch.object(base, "detect_persons_with_tracking", detect),
            mock.patch.object(base, "call_lmstudio_json", transport),
            redirect_stdout(io.StringIO()),
        ):
            result = ms2.run_milestone2_search(self.args, external_capture=reader)
        reader.release.assert_called_once_with()
        self.assertEqual(len(self.calls), result["vlm_call_count"])
        return result

    def test_two_solid_rescue_invites_do_not_authorize_third_normal_call(self):
        self.args.target_upper_pattern = "solid"
        self.args.target_upper_secondary_color = "none"
        self.args.max_person_vlm_calls_per_memory = 9

        def respond(kind, track):
            if kind == "lower_rescue":
                return {"error": "injected rescue failure"}
            attempts = sum(call[:2] == ("person", track) for call in self.calls)
            raw = json.loads(FIRST_RAW_TEXT if attempts == 1 else SECOND_RAW_TEXT)
            if attempts > 1:
                par = raw["par_attributes"]
                par["upper_pattern"] = {"value": "solid", "confidence": "high"}
                par["lower_color"] = {"value": "unknown", "confidence": "low"}
            return base.normalize_person_json(raw)

        result = self.run_search(lambda _: [1, 2], respond)
        self.assertEqual(
            [("person", 1), ("person", 2), ("person", 1), ("person", 2),
             ("lower_rescue", 1)],
            [call[:2] for call in self.calls],
        )
        self.assertEqual(1, result["vlm_attempt_skip_reason_counts"]["distinct_target_rescue_unavailable"])
        self.assertEqual("NOT_FOUND", result["status"])

    def test_shared_budget_leaves_no_unpaired_person_request(self):
        self.args.target_item = "backpack"
        self.args.max_total_vlm_calls = 9

        def respond(kind, _):
            if kind == "items":
                return base.normalize_items_json({"items": {
                    "bag": {"has_bag": True, "bag_type": "backpack"},
                    "carried_item": {"has_item": False, "item_type": "none"},
                }})
            if kind == "lower_rescue":
                return {"error": "injected rescue failure"}
            raw = json.loads(SECOND_RAW_TEXT)
            raw["par_attributes"]["lower_color"] = {"value": "unknown", "confidence": "low"}
            return base.normalize_person_json(raw)

        result = self.run_search(lambda elapsed: [1] if elapsed <= 2.5 else [1, 2, 3], respond)
        self.assertEqual(["person", "items", "lower_rescue", "person", "items", "lower_rescue"],
                         [call[0] for call in self.calls])
        self.assertEqual("NOT_FOUND", result["status"])

    def test_required_items_allow_success_only_after_both_responses(self):
        self.args.target_item = "backpack"

        def respond(kind, _):
            if kind == "person":
                return base.normalize_person_json(json.loads(SECOND_RAW_TEXT))
            self.assertEqual("items", kind)
            return base.normalize_items_json({"items": {
                "bag": {"has_bag": True, "bag_type": "backpack"},
                "carried_item": {"has_item": False, "item_type": "none"},
            }})

        result = self.run_search(lambda _: [1], respond)
        self.assertEqual(["person", "items"], [call[0] for call in self.calls])
        self.assertTrue(result["ms2_success"])
        self.assertTrue(Path(result["capture_best_path"]).is_file())

    def test_required_items_budget_blocks_incomplete_full_frame_fallback(self):
        self.args.target_item = "backpack"
        self.args.max_total_vlm_calls = 1
        self.args.enable_mannequin_full_frame_fallback = True
        result = self.run_search(lambda _: [], lambda *_: self.fail("incomplete evaluation"))
        self.assertEqual("NOT_FOUND", result["status"])
        self.assertEqual([], self.calls)

    def test_failed_required_items_cannot_be_compensated_by_person_score(self):
        self.args.target_item = "backpack"
        self.args.max_total_vlm_calls = 2
        self.args.decision_accept = "weak_candidate"

        def respond(kind, _):
            if kind == "items":
                return {"error": "injected items failure"}
            return base.normalize_person_json(json.loads(SECOND_RAW_TEXT))

        result = self.run_search(lambda _: [1], respond)
        self.assertEqual(["person", "items"], [call[0] for call in self.calls])
        self.assertEqual("ERROR", result["status"])
        self.assertFalse(result["ms2_success"])

    def test_late_rescue_response_cannot_produce_found(self):
        def respond(kind, _):
            if kind == "lower_rescue":
                self.clock += 0.5
                return {"raw_text": json.dumps({
                    field: {"value": value, "confidence": "high"}
                    for field, value in {
                        "lower_visible": "full", "lower_color": "blue",
                        "lower_pattern": "solid", "lower_type": "skirt",
                    }.items()
                })}
            raw = json.loads(FIRST_RAW_TEXT if self.clock < 119 else SECOND_RAW_TEXT)
            if self.clock >= 119:
                par = raw["par_attributes"]
                par["lower_color"] = {"value": "blue", "confidence": "high"}
                par["lower_pattern"] = {"value": "solid", "confidence": "high"}
                par["lower_type"] = {"value": "unknown", "confidence": "low"}
            return base.normalize_person_json(raw)

        result = self.run_search(lambda elapsed: [1] if elapsed >= 17.5 else [], respond)
        self.assertEqual(("lower_rescue", 1, 19.75, 0.25), self.calls[-1])
        self.assertEqual(120.25, self.clock)
        self.assertEqual("SEARCH_DEADLINE_REACHED", result["stop_reason"])
        self.assertFalse(result["ms2_success"])

    def test_stalled_transport_cannot_hold_the_search_waiter(self):
        release = threading.Event()
        entered = threading.Event()

        def stall(**_):
            entered.set()
            release.wait(timeout=5)
            return {}

        ms2.reset_stop_request()
        deadline = time.monotonic() + 0.1
        try:
            with mock.patch.object(base, "call_lmstudio_json", stall):
                with self.assertRaises(ms2.SearchDeadlineReached):
                    ms2.call_lmstudio_json_with_deadline(
                        deadline_mono=deadline, image_path=self.root / "unused.jpg",
                        prompt="", base_url="", model="", timeout_sec=6,
                        max_tokens=100, kind="person",
                    )
                self.assertTrue(entered.is_set())
                self.assertLess(time.monotonic() - deadline, 0.5)
        finally:
            release.set()

    def test_candidate_must_be_accepted_before_deadline_but_can_save_afterward(self):
        def respond(*_):
            return base.normalize_person_json(json.loads(SECOND_RAW_TEXT))

        ready = ms2.person_match_ready_for_photo_success

        def late_acceptance(*args, **kwargs):
            self.clock = 120.25
            return ready(*args, **kwargs)

        with mock.patch.object(ms2, "person_match_ready_for_photo_success", late_acceptance):
            late = self.run_search(lambda elapsed: [1] if elapsed >= 19.75 else [], respond)
        self.assertEqual("SEARCH_DEADLINE_REACHED", late["stop_reason"])
        self.assertFalse(late["ms2_success"])

        self.calls.clear()
        self.clock = 100.0
        save = ms2.save_person_match_success_artifacts

        def slow_save(**kwargs):
            self.clock = 120.25
            return save(**kwargs)

        with mock.patch.object(ms2, "save_person_match_success_artifacts", slow_save):
            saved = self.run_search(lambda elapsed: [1] if elapsed >= 19.75 else [], respond)
        self.assertTrue(saved["ms2_success"])
        self.assertTrue(Path(saved["capture_best_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
