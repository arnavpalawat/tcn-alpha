"""Integration tests for scripts/brain. Each test builds a throwaway git repo.

Run: python3 tests/test_brain.py -v
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "brain"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": "/dev/null"}


class BrainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = self.tmp / "proj"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "scripts" / "brain")
        self.env = {**os.environ, **GIT_ENV}
        self.env.pop("BRAIN_AGENT", None)
        self.env.pop("BRAIN_DIR", None)
        self.sh("git", "init", "-q", "-b", "main")
        self.sh("git", "add", "-A")
        self.sh("git", "commit", "-qm", "init")
        self.brain("init")
        self.bdir = self.tmp / "proj-brain"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def sh(self, *args, cwd=None, check=True, input=None, env=None):
        r = subprocess.run(args, cwd=cwd or self.repo, capture_output=True, text=True,
                           input=input, env={**self.env, **(env or {})})
        if check and r.returncode != 0:
            self.fail(f"{args} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
        return r

    def brain(self, *args, **kw):
        return self.sh(str(self.repo / "scripts" / "brain"), *args, **kw)

    def text(self):
        return (self.bdir / "BRAIN.md").read_text()

    # ------------------------------------------------------------------
    def test_init_creates_orphan_branch_worktree(self):
        self.assertTrue((self.bdir / "BRAIN.md").exists())
        # orphan: brain branch shares no history with main
        r = self.sh("git", "merge-base", "main", "brain", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("proj-brain", self.brain("path").stdout)
        # idempotent
        self.assertIn("already initialized", self.brain("init").stdout)

    def test_claim_done_flow_and_commits(self):
        cid = self.brain("claim", "loader", "--files", "src/data/", "--agent", "a1").stdout.strip()
        self.assertRegex(cid, r"^w-[0-9a-f]{4}$")
        self.assertIn(f"[{cid}]", self.brain("read", "Active Work").stdout)
        xid = self.brain("done", cid, "shipped loader").stdout.strip()
        t = self.text()
        self.assertNotIn(f"[{cid}]", t)
        self.assertIn(f"[{xid}]", t)
        self.assertIn("@a1", t)
        log = self.sh("git", "log", "--oneline", cwd=self.bdir).stdout
        self.assertIn("brain: done", log)
        self.assertEqual(self.sh("git", "status", "--porcelain", cwd=self.bdir).stdout, "")

    def test_overlapping_claim_rejected(self):
        self.brain("claim", "loader", "--files", "src/data", "--agent", "a1")
        r = self.brain("claim", "parser", "--files", "src/data/bars.py", "--agent", "a2", check=False)
        self.assertEqual(r.returncode, 3)
        self.assertIn("overlaps", r.stderr)
        self.assertEqual(self.text().count("- [w-"), 1)  # nothing written
        # sibling path with shared prefix is NOT overlap
        self.brain("claim", "x", "--files", "src/database", "--agent", "a2")
        # same agent may extend its own area
        self.brain("claim", "more", "--files", "src/data/x.py", "--agent", "a1")
        # --force overrides
        self.brain("claim", "forced", "--files", "src/data", "--agent", "a3", "--force")

    def test_unscoped_claim_conflicts_with_everything(self):
        self.brain("claim", "loader", "--files", "src/data", "--agent", "a1")
        r = self.brain("claim", "refactor everything", "--agent", "a2", check=False)
        self.assertEqual(r.returncode, 3)

    def test_messages(self):
        mid = self.brain("msg", "--from", "a1", "--to", "a2", "schema changed · see Contracts").stdout.strip()
        self.brain("msg", "--from", "a1", "--to", "all", "heads up")
        inbox = self.brain("inbox", "--agent", "a2").stdout
        self.assertIn(mid, inbox)
        self.assertIn("heads up", inbox)
        self.assertEqual(self.brain("inbox", "--agent", "a3").stdout.count("\n"), 1)  # only @all
        self.brain("ack", mid, "--reply", "ok")
        self.assertNotIn(mid, self.text())
        archive = "".join(p.read_text() for p in (self.bdir / "archive").glob("*.md"))
        self.assertIn(mid, archive)

    def test_decide_supersedes(self):
        d1 = self.brain("decide", "use parquet").stdout.strip()
        d2 = self.brain("decide", "use arrow ipc", "--supersedes", d1).stdout.strip()
        t = self.text()
        self.assertNotIn(d1, t)
        self.assertIn(d2, t)

    def test_replace_section_rejects_headings_and_archives(self):
        r = self.brain("replace-section", "Contracts", input="## bad\n", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.brain("replace-section", "Contracts", "--archive-old", input="- bars: parquet\n")
        self.assertIn("- bars: parquet", self.brain("read", "Contracts").stdout)
        archive = "".join(p.read_text() for p in (self.bdir / "archive").glob("*.md"))
        self.assertIn("(none yet)", archive)

    def test_mechanical_compaction_expires_stale(self):
        cid = self.brain("claim", "old", "--files", "a", "--agent", "a1").stdout.strip()
        p = self.bdir / "BRAIN.md"
        p.write_text(p.read_text().replace(f"[{cid}] 20", f"[{cid}] 19", 1))  # make it ancient
        self.sh("git", "commit", "-qam", "age", cwd=self.bdir)
        self.assertIn("1 item(s) archived", self.brain("compact").stdout)
        self.assertNotIn(cid, self.text())

    def test_budget_and_stop_hook(self):
        body = "".join(f"- fact {i}\n" for i in range(300))
        self.brain("replace-section", "Snapshot", input=body)
        self.assertEqual(self.brain("check", check=False).returncode, 1)
        r = self.brain("hook-stop", input=json.dumps({"stop_hook_active": False}), check=False)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Compact it semantically", r.stderr)
        # loop guard
        r = self.brain("hook-stop", input=json.dumps({"stop_hook_active": True}), check=False)
        self.assertEqual(r.returncode, 0)
        self.brain("replace-section", "Snapshot", "--archive-old", input="- short\n")
        self.assertEqual(self.brain("check").returncode, 0)
        self.assertEqual(self.brain("hook-stop", input="{}").returncode, 0)

    def test_concurrent_writes_not_lost(self):
        def claim(i):
            return self.brain("claim", f"t{i}", "--files", f"p{i}", "--agent", f"a{i}").stdout.strip()
        with ThreadPoolExecutor(8) as ex:
            ids = list(ex.map(claim, range(16)))
        t = self.text()
        for i in ids:
            self.assertIn(f"[{i}]", t)

    def test_feature_worktree_shares_same_brain(self):
        wt = self.tmp / "proj-feat"
        self.sh("git", "worktree", "add", "-q", str(wt), "-b", "feat/x")
        r = self.sh(str(wt / "scripts" / "brain"), "claim", "feat work", "--files", "f", cwd=wt)
        cid = r.stdout.strip()
        line = [l for l in self.text().splitlines() if cid in l][0]
        self.assertIn("@feat/x", line)  # default agent = branch
        self.assertIn(cid, self.brain("read").stdout)  # visible from main worktree immediately

    def test_sync_across_clones_via_upstream(self):
        remote = self.tmp / "remote.git"
        self.sh("git", "init", "-q", "--bare", str(remote))
        self.sh("git", "remote", "add", "origin", str(remote))
        self.sh("git", "push", "-q", "origin", "main")
        self.sh("git", "push", "-q", "-u", "origin", "brain", cwd=self.bdir)
        # second machine
        clone = self.tmp / "other"
        self.sh("git", "clone", "-q", str(remote), str(clone), cwd=self.tmp)
        self.sh("git", "fetch", "-q", "origin", "brain", cwd=clone)
        self.sh(str(clone / "scripts" / "brain"), "init", cwd=clone)
        other = lambda *a, **kw: self.sh(str(clone / "scripts" / "brain"), *a, cwd=clone, **kw)
        cid = self.brain("claim", "here", "--files", "a", "--agent", "m1").stdout.strip()
        self.assertIn(cid, other("read").stdout)  # pulled on read
        r = other("claim", "there", "--files", "a", "--agent", "m2", check=False)
        self.assertEqual(r.returncode, 3)  # cross-machine overlap detected
        mid = other("msg", "--to", "m1", "--from", "m2", "can I take a/?").stdout.strip()
        self.assertIn(mid, self.brain("read").stdout)

    def test_session_start_hook(self):
        out = self.brain("hook-session-start").stdout
        self.assertIn("[brain]", out)
        self.assertIn("## Active Work", out)

    def test_precommit_hook_blocks_when_over_budget(self):
        hooks = self.repo / ".githooks"
        hooks.mkdir()
        shutil.copy(SCRIPT.parent.parent / ".githooks" / "pre-commit", hooks / "pre-commit")
        self.sh("git", "config", "core.hooksPath", ".githooks")
        self.brain("replace-section", "Snapshot", input="".join(f"- f{i}\n" for i in range(300)))
        (self.repo / "x.txt").write_text("x")
        self.sh("git", "add", "x.txt")
        self.assertNotEqual(self.sh("git", "commit", "-qm", "x", check=False).returncode, 0)
        self.sh("git", "commit", "-qm", "x", env={"BRAIN_SKIP": "1"})


if __name__ == "__main__":
    unittest.main()
