from argparse import Namespace
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay
from persistence import process_totals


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
