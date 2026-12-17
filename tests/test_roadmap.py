"""Work-package roadmap + handoff tests for `scripts/brain wp`.

Run: python3 tests/test_roadmap.py -v
"""
import json
import unittest
from pathlib import Path

from test_brain import BrainCase

FIXTURE = """
[decisions]
K = "a user decision"

[[wp]]
id = "A"
phase = 0
lane = "data"
title = "first"
deps = []
paths = ["src/a"]

[[wp]]
id = "B"
phase = 1
lane = "det"
title = "needs A and decision K"
deps = ["A"]
decisions = ["K"]
paths = ["src/b"]

[[wp]]
id = "C"
phase = 1
lane = "val"
title = "needs A"
deps = ["A"]
paths = ["src/c"]

[[wp]]
id = "G"
phase = 1
lane = "integrator"
title = "gate"
deps = ["B", "C"]
kind = "gate"

[[wp]]
id = "D"
phase = 2
lane = "models"
title = "after gate"
deps = ["G"]
paths = ["src/d"]
"""


class RoadmapTest(BrainCase):
    def setUp(self):
        super().setUp()
        self.rm = self.tmp / "roadmap.toml"
        self.rm.write_text(FIXTURE)
        self.env["BRAIN_ROADMAP"] = str(self.rm)

    def state(self):
        return json.loads((self.bdir / "roadmap-state.json").read_text())

    def messages(self):
        return self.brain("read", "Messages").stdout

    def test_ready_list_and_waves(self):
        out = self.brain("wp", "list", "--ready").stdout
        self.assertIn("A ", out)
        self.assertNotIn("B ", out)
        waves = self.brain("wp", "waves").stdout
        self.assertIn("wave  0: A", waves)
        self.assertIn("wave  1: B  C", waves)

    def test_invalid_roadmaps_rejected(self):
        self.rm.write_text(FIXTURE.replace('deps = ["G"]', 'deps = ["NOPE"]'))
        self.assertIn("unknown WP NOPE", self.brain("wp", "list", check=False).stderr)
        self.rm.write_text(FIXTURE.replace('id = "A"\nphase = 0\nlane = "data"\ntitle = "first"\ndeps = []',
                                           'id = "A"\nphase = 0\nlane = "data"\ntitle = "first"\ndeps = ["D"]'))
        self.assertIn("cycle", self.brain("wp", "list", check=False).stderr)

    def test_session_start_shows_roadmap(self):
        out = self.brain("hook-session-start").stdout
        self.assertIn("[roadmap] ready: A", out)


if __name__ == "__main__":
    unittest.main()
