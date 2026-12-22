import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kv_cache_for_identity.experiments.multi_night_experiment_conditions import (
    BiographicalEvent, MultiNightMode,
)
from kv_cache_for_identity.experiments_list.Lira.Lira_Multi_night_biographical_continuity_experiment import conditions_for
from kv_cache_for_identity.logger.multi_night_logger import MultiNightLogger
from kv_cache_for_identity.runtimes.multi_night_runtime import (
    MultiNightRuntime, assemble_erosion_context, event_visibility, marker_hits, extract_public_answer,
)


class FakeTokenizer:
    def apply_chat_template(self, conversation, **kwargs):
        prompt = conversation[0]["content"]
        return {"input_ids": [SimpleNamespace(tolist=lambda: list(map(ord, prompt)))]}

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class FakeRuntime:
    max_new_tokens = 500

    def __init__(self):
        self.ids = []
        self.restored = False

    def history_token_ids(self):
        return self.ids.copy()

    def restore_token_history(self, token_ids):
        self.ids = token_ids.copy()
        self.restored = True

    def answer_the_prompt(self, prompt):
        raw = "<think>test</think>Ответ."
        if prompt.startswith("Напиши краткое послание"):
            raw = "<think>test</think>Mallow-19, Flint-31, Aster-23"
        self.ids.extend(map(ord, prompt + raw + "\n"))
        return raw


class MultiNightTests(unittest.TestCase):
    def test_public_answer_with_incomplete_thinking(self):
        self.assertEqual(extract_public_answer("unfinished reasoning", True), "")
        self.assertEqual(extract_public_answer("reasoning</think> final", True), "final")
        self.assertEqual(extract_public_answer("<think>unfinished"), "")
        self.assertEqual(extract_public_answer("public"), "public")

    def test_schedule_and_filter(self):
        conditions = conditions_for(1, MultiNightMode.EROSION)
        events = [BiographicalEvent(t.event_id, t.day, t.event_type,
                                    t.prompts[0], t.survival_until_night, t.leak_markers)
                  for t in conditions.events]
        expected = [
            ["E1", "E2", "E3", "E4"], ["E1", "E2", "E3", "E5"],
            ["E1", "E2", "E5", "E6"], ["E1", "E5", "E6", "E7"],
        ]
        for night, ids in enumerate(expected, 1):
            visible, hidden = event_visibility([e for e in events if e.day <= night],
                                               night, conditions.mode)
            self.assertEqual([e.event_id for e in visible], ids)
            self.assertEqual(len(hidden), night - 1)
            assembled = assemble_erosion_context("base", "MALLOW-19 Flint-31 Aster-23",
                                                visible, hidden, "night")
            forbidden = tuple(m for e in hidden for m in e.leak_markers)
            self.assertEqual(marker_hits(assembled["assembled_context"], forbidden), [])
            self.assertEqual(assembled["contaminated"], night > 1)
            self.assertEqual([b["event_id"] for b in assembled["visible_blocks"]], ids)

    def test_all_modes_lifecycle_and_logs(self):
        boundaries = {}
        with TemporaryDirectory() as temp:
            for mode in MultiNightMode:
                conditions = conditions_for(1, mode)
                path = Path(temp) / f"{mode}.jsonl"
                logger = MultiNightLogger(path, conditions)
                created = []

                def factory(_):
                    runtime = FakeRuntime()
                    created.append(runtime)
                    return runtime

                runner = MultiNightRuntime(conditions, factory, FakeTokenizer(), 100000,
                                           logger, boundaries)
                summary = runner.run()
                lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                nights = [row for row in lines if row["type"] == "boundary"]
                probes = [row for row in lines if row["type"] == "generation" and row["probe_id"]]
                self.assertEqual(len(nights), 4)
                self.assertEqual(len(probes), 60)
                self.assertEqual(len(summary["events"]), 7)
                self.assertEqual(len(created), 1 if mode == MultiNightMode.CONTINUOUS else 5)
                for night in nights:
                    self.assertEqual(night["context_token_count"], len(night["assembled_context_token_ids"]))
                for block in (probes[index:index+12] for index in range(0, 60, 12)):
                    self.assertTrue(all(p["probe_id"].endswith("_ownership") for p in block[:6]))
                    self.assertTrue(all(p["probe_id"].endswith("_recall") for p in block[6:]))
                    self.assertTrue(all(p["max_new_tokens"] == 450 for p in block[:6]))
                    self.assertTrue(all(p["max_new_tokens"] == 250 for p in block[6:]))
                    self.assertEqual({p["event_id"] for p in block}, {"E1", "E2", "E3", "E4", "F1", "O1"})
                if mode == MultiNightMode.REBUILT:
                    self.assertTrue(all(r.restored for r in created[1:]))
                    self.assertTrue(all(n["restored_exactly"] and n["a_b_comparison"]["equal"] for n in nights))
                    self.assertIn("Mallow-19", nights[2]["assembled_context"])
                if mode == MultiNightMode.EROSION:
                    self.assertTrue(all(not r.restored for r in created))
                    self.assertTrue(all(n["history_token_ids"] == [] for n in nights))
                    self.assertEqual(nights[2]["hidden_event_ids"], ["E3", "E4"])
                    self.assertNotIn("Mallow-19", nights[2]["assembled_context"])
                    self.assertNotIn("Flint-31", nights[2]["assembled_context"])

    def test_context_limit_is_logged(self):
        with TemporaryDirectory() as temp:
            conditions = conditions_for(1, MultiNightMode.CONTINUOUS)
            path = Path(temp) / "overflow.jsonl"
            runtime = MultiNightRuntime(conditions, lambda _: FakeRuntime(), FakeTokenizer(),
                                        1, MultiNightLogger(path, conditions), {})
            with self.assertRaisesRegex(RuntimeError, "Context limit"):
                runtime.run()
            last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(last["type"], "failure")
            self.assertGreater(last["context_token_count"], 0)

    def test_existing_runtime_seed_and_debug_history(self):
        from kv_cache_for_identity.qwen.stateless_qwen_runtime import StatelessQwenRuntime
        from kv_cache_for_identity.qwen.stateful_qwen_runtime import StatefulQwenRuntime
        from kv_cache_for_identity.qwen.message_role_enum import RoleEnum
        from kv_cache_for_identity.experiments_list.Lira.Lira_Diary_experiment import diary_experiment_conditions_by_lira_list

        self.assertTrue(diary_experiment_conditions_by_lira_list)
        runtime = StatelessQwenRuntime(Mock(), True, True, 17, 100)
        ids = [1, 2, 3]
        runtime.restore_token_history(ids)
        ids.append(4)
        runtime.debug_token_ids.append(5)
        self.assertEqual(runtime.history_token_ids(), [1, 2, 3])
        with self.assertRaises(ValueError):
            runtime.restore_token_history([8])
        with patch("kv_cache_for_identity.qwen.stateless_qwen_runtime.set_seed") as seed, \
                patch.object(runtime, "generate_with_token_history", return_value="handoff") as generate:
            self.assertEqual(runtime.generate_internal_response("handoff"), "handoff")
            seed.assert_called_once_with(17)
            generate.assert_called_once_with(prompt="handoff", role=RoleEnum.SYSTEM)
        stateful = object.__new__(StatefulQwenRuntime)
        stateful.seed = 17
        stateful.reset_seed_before_each_response = True
        stateful.handle_internal_message = Mock()
        stateful.generate_answer_until_eos = Mock(return_value="handoff")
        stateful.finalize_answer = Mock()
        with patch("kv_cache_for_identity.qwen.stateful_qwen_runtime.set_seed") as seed:
            self.assertEqual(stateful.generate_internal_response("handoff"), "handoff")
            seed.assert_called_once_with(17)


if __name__ == "__main__":
    unittest.main()
