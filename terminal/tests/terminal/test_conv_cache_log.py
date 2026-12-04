"""#W3: ConvCacheLog must parse both the old engine log shape (parked=P bytes=B evictions=E) and the
0.1.48+ shape (the entries= family: entries=E bytes=B parks=...), plus the new separate evicted= report.
Each poll() call reads from a temp file from offset 0, so the fixtures are just the raw engine stderr lines."""
import os
import tempfile
import unittest

from serve.server import ConvCacheLog


def poll_lines(lines: list[str]) -> dict:
    """Write `lines` to a temp log file and run one poll() from the start, returning the parsed state."""
    fd, path = tempfile.mkstemp(prefix="conv-cache-log-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        return ConvCacheLog().poll(path, 0)
    finally:
        os.remove(path)


class OldShapeTests(unittest.TestCase):
    def test_parked_old_shape(self):
        st = poll_lines(["strata serve: conversation cache: parked 12 tokens in 3.4 ms; parked=4 bytes=1024 evictions=2"])
        self.assertEqual(st["parks"], 1)
        self.assertEqual(st["restores"], 0)
        self.assertEqual(st["parked"], 4)
        self.assertEqual(st["bytes"], 1024)
        self.assertEqual(st["evictions"], 2)
        self.assertEqual(st["last_event"], "parked")
        self.assertEqual(st["last_tokens"], 12)

    def test_restored_old_shape_no_evictions(self):
        st = poll_lines(["strata serve: conversation cache: restored 12 tokens (checkpoint) in 1.1 ms; parked=4 bytes=1024"])
        self.assertEqual(st["parks"], 0)
        self.assertEqual(st["restores"], 1)
        self.assertEqual(st["last_event"], "restored")
        self.assertEqual(st["evictions"], 0)  # reset seeds 0; old restored line carries none to override

    def test_skipped_old_shape(self):
        st = poll_lines(["strata serve: conversation cache: skipped 12 tokens in 0.2 ms; parked=4 bytes=1024 evictions=1"])
        self.assertEqual(st["parks"], 0)
        self.assertEqual(st["restores"], 0)  # skipped counts neither way
        self.assertEqual(st["parked"], 4)


class NewShapeTests(unittest.TestCase):
    def test_parked_entries_family(self):
        st = poll_lines(["strata serve: conversation cache: parked 12 tokens to disk in 3.4 ms; "
                         "entries=4 bytes=1024 parks=3 snapshot_bytes=2048 reused_kv_bytes=0 dir_bytes=512"])
        self.assertEqual(st["parks"], 1)   # parks is an event counter: one parked line = one event
        self.assertEqual(st["restores"], 0)
        self.assertEqual(st["parked"], 4)   # new engine reports the count as entries=
        self.assertEqual(st["bytes"], 1024)
        self.assertEqual(st["last_event"], "parked")
        self.assertEqual(st["last_tokens"], 12)

    def test_restored_entries_family(self):
        st = poll_lines(["strata serve: conversation cache: restored 12 tokens (live) in 1.1 ms; entries=4 disk_bytes=1024"])
        self.assertEqual(st["parks"], 0)
        self.assertEqual(st["restores"], 1)
        self.assertEqual(st["parked"], 4)
        self.assertEqual(st["bytes"], 1024)
        self.assertEqual(st["last_event"], "restored")

    def test_evicted_separate_report(self):
        st = poll_lines(["strata serve: conversation cache: evicted 2 parked record(s) under the spill budget "
                         "(the park write itself succeeded); evictions=7"])
        self.assertEqual(st["evictions"], 7)


class MixedShapeTests(unittest.TestCase):
    def test_new_then_old_then_evicted(self):
        st = poll_lines([
            "strata serve: conversation cache: parked 12 tokens to disk in 3.4 ms; entries=4 bytes=1024 parks=3 snapshot_bytes=2048 reused_kv_bytes=0 dir_bytes=512",
            "some unrelated engine line",
            "strata serve: conversation cache: restored 12 tokens (checkpoint) in 1.1 ms; parked=4 bytes=1024",
            "strata serve: conversation cache: evicted 1 parked record(s) under the spill budget (the park write itself succeeded); evictions=9",
            "strata serve: conversation cache: dropped 3 superseded copies of this conversation; parked=4",
        ])
        self.assertEqual(st["parks"], 1)   # one parked line (event counter)
        self.assertEqual(st["restores"], 1)
        self.assertEqual(st["parked"], 4)
        self.assertEqual(st["bytes"], 1024)
        self.assertEqual(st["evictions"], 9)
        self.assertEqual(st["last_event"], "restored")  # last stateful event wins

    def test_skipped_new_shape_keeps_last_success_and_counts_refusal(self):
        st = poll_lines([
            "strata serve: conversation cache: restored 12 tokens in 1.1 ms; entries=4 disk_bytes=1024",
            "strata serve: conversation cache: skipped 25 tokens in 0.2 ms; entries=2 bytes=512 evictions=3",
        ])
        self.assertEqual(st["last_event"], "restored")
        self.assertEqual(st["last_tokens"], 12)
        self.assertEqual(st["refused"], {"put": 1})
        self.assertEqual((st["parked"], st["bytes"], st["evictions"]), (2, 512, 3))

    def test_dropped_updates_parked_only(self):
        st = poll_lines([
            "strata serve: conversation cache: parked 12 tokens to disk in 3.4 ms; entries=4 bytes=1024 parks=1 snapshot_bytes=2048 reused_kv_bytes=0 dir_bytes=512",
            "strata serve: conversation cache: dropped 3 superseded copies of this conversation; parked=1",
        ])
        self.assertEqual(st["parks"], 1)
        self.assertEqual(st["parked"], 1)


if __name__ == "__main__":
    unittest.main()
