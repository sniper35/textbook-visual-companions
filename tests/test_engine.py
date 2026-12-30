"""Runs the engine's regression tests: every tests/engine_*.mjs (Node) and tests/engine_*.py (Chrome).

Each fix of engine/ adds a check that fails without it. ENGINE_DIR points them at another copy."""

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class EngineTests(unittest.TestCase):
    def run_test(self, *command):
        r = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_node(self):
        for test in sorted(HERE.glob("engine_*.mjs")):
            with self.subTest(test.name):
                self.run_test("node", str(test))

    def test_browser(self):
        for test in sorted(HERE.glob("engine_*.py")):
            with self.subTest(test.name):
                self.run_test(sys.executable, str(test))


if __name__ == "__main__":
    unittest.main()
