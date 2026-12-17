"""Work-package roadmap + handoff tests for `scripts/brain wp`.

Run: python3 tests/test_roadmap.py -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pytest runs with --import-mode=importlib
from test_brain import BrainCase  # noqa: E402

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

    def finish(self, wid, slug, agent):
        """start → commit → done → merge to main → merged. Returns merged stderr."""
        wt = self.tmp / "proj" / ".worktrees" / slug
        self.brain("wp", "start", wid, "--agent", agent)
        self.write(wt, f"src/{slug}/x.py", 3)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", f"Build {wid}", cwd=wt)
        self.brain("wp", "done", wid, f"{wid} api is x.py")
        self.sh("git", "merge", "-q", "--ff-only", f"wp/{slug}")
        return self.brain("wp", "merged", wid).stderr

    def test_ready_list_and_waves(self):
        out = self.brain("wp", "list", "--ready").stdout
        self.assertIn("A ", out)
        self.assertNotIn("B ", out)
        waves = self.brain("wp", "waves").stdout
        self.assertIn("wave  0: A", waves)
        self.assertIn("wave  1: B  C", waves)

    def test_start_creates_worktree_claim_and_state(self):
        r = self.brain("wp", "start", "A", "--agent", "a1")
        wt = self.repo / ".worktrees" / "a"
        self.assertEqual(Path(r.stdout.strip()).resolve(), wt.resolve())
        self.assertTrue((wt / "scripts" / "brain").exists())
        rec = self.state()["wps"]["A"]
        self.assertEqual((rec["status"], rec["branch"], rec["agent"]), ("active", "wp/a", "a1"))
        claim = [l for l in self.brain("read", "Active Work").stdout.splitlines() if rec["claim"] in l][0]
        self.assertIn("wp/a", claim)
        self.assertIn("files: src/a", claim)
        # the claim satisfies the commit hooks in the new worktree
        self.write(wt, "src/a/x.py", 2)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "x", cwd=wt)

    def test_start_refuses_blocked_gate_and_unreasoned_force(self):
        r = self.brain("wp", "start", "B", "--agent", "b1", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("waits on A, decision K", r.stderr)
        r = self.brain("wp", "start", "G", "--agent", "x", check=False)
        self.assertIn("only the user approves", r.stderr)
        r = self.brain("wp", "start", "C", "--agent", "c1", "--force", check=False)
        self.assertIn("--force needs --reason", r.stderr)
        self.brain("wp", "start", "C", "--agent", "c1", "--force", "--reason", "user said build early")
        self.assertEqual(self.state()["wps"]["C"]["forced"], "user said build early")
        self.assertNotIn("B", self.state()["wps"])  # failed starts leave no state

    def test_force_overrides_claim_overlap_with_reason(self):
        self.brain("claim", "broad", "--files", "src", "--agent", "other")
        r = self.brain("wp", "start", "A", "--agent", "a1", check=False)
        self.assertEqual(r.returncode, 3)
        self.assertFalse((self.repo / ".worktrees" / "a").exists())  # no worktree on failure
        self.brain("wp", "start", "A", "--agent", "a1", "--force", "--reason", "owner messaged")

    def test_full_handoff_chain(self):
        err = self.finish("A", "a", "a1")
        msgs = self.messages()
        self.assertIn("MERGE REQUEST A", msgs)  # done → integrator
        self.assertIn("HANDOFF A merged", msgs)
        self.assertIn("now ready: C (val)", msgs)
        self.assertNotIn("B (det)", msgs)  # still waiting on decision K
        self.assertIn("note: A api is x.py", msgs)
        self.assertIn("now ready", err)
        # dependents see the finisher's handoff note
        self.assertIn("handoff from A", self.brain("wp", "show", "C").stdout)
        # settling the decision unlocks B and announces it
        self.brain("decide", "--key", "K", "chose option 1")
        self.assertIn("HANDOFF decision K settled", self.messages())
        self.assertIn("B (det)", self.messages())
        self.finish("B", "b", "b1")
        self.finish("C", "c", "c1")
        self.assertIn("needs USER approval: G", self.messages())
        self.assertIn("G      awaiting-user", self.brain("wp", "list").stdout)
        self.brain("wp", "approve", "G", "--note", "looks good")
        self.assertIn("gate G approved", self.messages())
        self.assertIn("D (models)", self.messages())
        # claims closed into Recently Done with the note
        self.assertEqual(self.brain("read", "Active Work").stdout.count("- [w-"), 0)
        self.assertIn("A merged @", self.brain("read", "Recently Done").stdout)

    def test_shared_claim_survives_until_last_wp_merged(self):
        self.rm.write_text(FIXTURE.replace('deps = ["A"]\npaths = ["src/c"]', 'deps = []\npaths = ["src/c"]'))
        cid = self.brain("claim", "A and C", "--files", "src/a", "src/c", "--agent", "a1").stdout.strip()
        for w in ("A", "C"):
            self.brain("wp", "start", w, "--adopt", cid, "--agent", "a1")
        self.write(self.repo, "src/a/x.py", 1)
        self.sh("git", "add", "-A")
        self.sh("git", "commit", "-qm", "a", env={"BRAIN_SKIP": "1"})  # test setup on main
        for w in ("A", "C"):
            self.brain("wp", "done", w, "n", env={"BRAIN_SKIP": "1"})
        self.state()  # adopted WPs record branch main here
        self.brain("wp", "merged", "A")
        self.assertIn(cid, self.brain("read", "Active Work").stdout)  # C still uses it
        self.brain("wp", "merged", "C")
        self.assertNotIn(cid, self.brain("read", "Active Work").stdout)

    def test_merged_refuses_until_on_main(self):
        self.brain("wp", "start", "A", "--agent", "a1")
        wt = self.repo / ".worktrees" / "a"
        self.write(wt, "src/a/x.py", 1)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "x", cwd=wt)
        r = self.brain("wp", "merged", "A", check=False)
        self.assertIn("not in review", r.stderr)
        self.brain("wp", "done", "A", "n")
        r = self.brain("wp", "merged", "A", check=False)
        self.assertIn("not on main yet", r.stderr)
        self.assertEqual(self.state()["wps"]["A"]["status"], "review")

    def test_done_again_in_review_refreshes_sha_and_note(self):
        self.brain("wp", "start", "A", "--agent", "a1")
        wt = self.repo / ".worktrees" / "a"
        for i, note in enumerate(("first", "second")):
            self.write(wt, f"src/a/x{i}.py", 1)
            self.sh("git", "add", "-A", cwd=wt)
            self.sh("git", "commit", "-qm", f"c{i}", cwd=wt)
            self.brain("wp", "done", "A", note)
        rec = self.state()["wps"]["A"]
        head = self.sh("git", "rev-parse", "--short", "wp/a").stdout.strip()
        self.assertEqual((rec["status"], rec["sha"], rec["note"]), ("review", head, "second"))

    def test_gate_approval_requires_deps(self):
        r = self.brain("wp", "approve", "G", "--note", "x", check=False)
        self.assertIn("waits on B, C", r.stderr)
        r = self.brain("wp", "approve", "A", "--note", "x", check=False)
        self.assertIn("not a gate", r.stderr)

    def test_unknown_decision_key_rejected(self):
        r = self.brain("decide", "--key", "ZZ", "x", check=False)
        self.assertIn("unknown decision key", r.stderr)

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
