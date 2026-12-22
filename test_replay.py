from argparse import Namespace
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay
from checkpoint_io import checkpoint_traffic
from persistence import cache_events_by_request, process_totals, review_pairs


class ReplayTests(unittest.TestCase):
    def test_schedules_share_exact_prompts(self):
        config = dict(sessions=3, session=None, turns=2, prefix_words=12, turn_words=6)
        serial = list(replay.prompts(Namespace(**config, schedule="serial")))
        interleaved = list(replay.prompts(Namespace(**config, schedule="interleaved")))
        self.assertCountEqual(serial, interleaved)
        self.assertNotEqual(serial, interleaved)

        config["session"] = 2
        isolated = list(replay.prompts(Namespace(**config, schedule="interleaved")))
        self.assertEqual(isolated, [event for event in interleaved if event[1] == 2])

    def test_incomplete_stream_fails(self):
        @contextmanager
        def response(*args):
            yield BytesIO(b'{"response":"One part","done":false}\n')

        with patch.object(replay, "http_response", response):
            with self.assertRaisesRegex(RuntimeError, "before reporting completion"):
                replay.generate("http://127.0.0.1", {}, False)

    def test_chat_continues_with_the_generated_history(self):
        config = Namespace(sessions=2, session=None, turns=2, prefix_words=12,
                           turn_words=6, schedule="interleaved", resume_after_turn=None)
        replies = {}
        events = []
        for kind, session, turn, messages in replay.chat_prompts(config, replies):
            events.append((kind, session, turn, messages))
            if kind == "turn":
                replies[session, turn] = f"Reply {session}/{turn}"
        self.assertEqual([row[:3] for row in events], [
            ("turn", 0, 0), ("turn", 1, 0), ("turn", 0, 1), ("turn", 1, 1),
            ("resume", 0, 2), ("resume", 1, 2),
        ])
        self.assertEqual(events[0][3], events[4][3][:2])
        for session, (_, _, _, messages) in enumerate(events[-2:]):
            self.assertEqual([message["content"] for message in messages if message["role"] == "assistant"],
                             [f"Reply {session}/0", f"Reply {session}/1"])
            self.assertEqual(messages[-1]["role"], "user")
            self.assertNotEqual(messages[-1], messages[-3])

    def test_chat_can_resume_an_earlier_turn(self):
        config = Namespace(sessions=1, session=None, turns=2, prefix_words=12,
                           turn_words=6, schedule="interleaved", resume_after_turn=1)
        replies = {(0, 0): "first reply", (0, 1): "discarded reply"}
        first, second, resume = replay.chat_prompts(config, replies)
        self.assertEqual(first[:3], ("turn", 0, 0))
        self.assertEqual(second[:3], ("turn", 0, 1))
        self.assertEqual(resume[:3], ("resume", 0, 1))
        self.assertEqual(resume[3][:-1], second[3][:-1])
        self.assertEqual(resume[3][-1]["role"], "user")

    def test_chat_stream_reads_content_and_ignores_thinking(self):
        @contextmanager
        def response(address, path, data):
            self.assertEqual(path, "/api/chat")
            yield BytesIO(
                b'{"message":{"thinking":"Private"},"done":false}\n'
                b'{"message":{"content":"Work "},"done":false}\n'
                b'{"message":{"content":"recorded"},"done":true,"eval_count":3}\n'
            )

        with patch.object(replay, "http_response", response):
            result, timing, reply = replay.generate("http://127.0.0.1", {"messages": []}, False)
        self.assertEqual(result["eval_count"], 3)
        self.assertEqual(reply, "Work recorded")
        self.assertNotIn("output_text", timing)

    def test_trace_distinguishes_the_chat_turn_and_unload(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                'msg="evicting leaf"\n[GIN] POST "/api/chat"\n'
                '[GIN] POST "/api/generate"\n'
                'msg="KV checkpoint drain incomplete at shutdown" error="context deadline exceeded"\n'
                'msg="KV checkpoint restored" tokens=42\n[GIN] POST "/api/chat"\n'
            )
            self.assertEqual(cache_events_by_request(path), [([], 1, False), ([], 0, False), ([42], 0, True)])

    def test_checkpoint_traffic_uses_the_runner_shutdown_boundary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                'msg="KV checkpoint saved" tokens=21 bytes=100\n'
                '[GIN] POST "/api/chat"\n[GIN] POST "/api/generate"\n'
                'msg="stopping mlx runner subprocess" pid=200\n'
                'msg="KV checkpoint saved" tokens=42 bytes=200\n'
                'msg="KV checkpoint abandoned" tokens=43 bytes=70\n'
                'msg="MLX runner stopped"\n'
                'msg="KV checkpoint restored" tokens=42 bytes=200\n'
                '[GIN] POST "/api/chat"\n'
                'msg="KV checkpoint saved" tokens=50 bytes=300\n'
            )
            self.assertEqual(checkpoint_traffic(path, {200}, 2, 3), {
                "saved_before": {"files": 1, "bytes": 100},
                "saved_during": {"files": 1, "bytes": 200},
                "abandoned_during": {"files": 1, "bytes": 70},
                "restored": {"files": 1, "bytes": 200},
            })

    def test_pair_rejects_different_assistant_histories(self):
        stock = {
            "run": {"chat": True, "engine_sha256": "stock", "disk_cache_mib": 1024},
            "workload": [("turn", "same"), ("resume", "stock-history")],
        }
        patched = {
            "run": {**stock["run"], "engine_sha256": "patched"},
            "workload": [("turn", "same"), ("resume", "different-history")],
        }
        with self.assertRaisesRegex(ValueError, "differs in request content"):
            review_pairs({"1-stock": stock, "1-patched": patched})

    def test_model_switch_preloads_another_runner(self):
        args = Namespace(model="primary", switch_model="alternate", context=8192)
        snapshots = [{100: 5, 200: 20}, {100: 5, 300: 30}]
        with (
            patch.object(replay, "process_tree", side_effect=snapshots),
            patch.object(replay, "request", side_effect=[{}, {"models": [{"name": "alternate"}]}]) as request,
        ):
            self.assertEqual(replay.transition_runner("http://127.0.0.1", args, 100), ([200], [300]))
        self.assertEqual(request.call_args_list[0].args, (
            "http://127.0.0.1", "/api/generate",
            {"model": "alternate", "keep_alive": "15m", "stream": False, "options": {"num_ctx": 8192}},
        ))

    def test_explicit_unload_still_leaves_no_model_active(self):
        args = Namespace(model="primary", switch_model=None)
        with (
            patch.object(replay, "process_tree", side_effect=[{100: 5, 200: 20}, {100: 5}]),
            patch.object(replay, "request", side_effect=[{}, {"models": []}]) as request,
        ):
            self.assertEqual(replay.transition_runner("http://127.0.0.1", args, 100), ([200], []))
        self.assertEqual(request.call_args_list[0].args, (
            "http://127.0.0.1", "/api/generate", {"model": "primary", "keep_alive": 0},
        ))

    def test_pair_rejects_different_alternate_models(self):
        stock = {
            "run": {"engine_sha256": "stock", "disk_cache_mib": 1024,
                    "switch_model": "alternate", "switch_model_digest": "old-model"},
            "workload": [("turn", "identical")],
        }
        patched = {
            "run": {**stock["run"], "engine_sha256": "patched", "switch_model_digest": "new-model"},
            "workload": stock["workload"],
        }
        with self.assertRaisesRegex(ValueError, "different model transitions"):
            review_pairs({"1-stock": stock, "1-patched": patched})

    def test_disk_accounting_tracks_process_identity(self):
        mib = 1024 * 1024

        def sample(pid, born, footprint, reads, writes):
            return dict(pid=pid, start_abstime=born, physical_footprint_bytes=footprint * mib,
                        disk_read_bytes=reads * mib, disk_write_bytes=writes * mib)

        samples = [
            [sample(20, 1, 3, 2, 1), sample(23, 2, 9, 4, 2)],
            [sample(20, 1, 4, 3, 1), sample(23, 2, 6, 4, 5)],
            [sample(20, 1, 4, 3, 1), sample(23, 3, 3, 2, 1)],
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text("\n".join(json.dumps({"processes": row}) for row in samples))
            self.assertEqual(process_totals(path), (12.0, 9.0, 7.0))


if __name__ == "__main__":
    unittest.main()
