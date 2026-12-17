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


class BrainCase(unittest.TestCase):
    """Throwaway repo + brain; helpers only (no tests)."""
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = self.tmp / "proj"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "scripts" / "brain")
        shutil.copytree(SCRIPT.parent.parent / ".githooks", self.repo / ".githooks")
        self.env = {**os.environ, **GIT_ENV}
        for k in ("BRAIN_AGENT", "BRAIN_DIR", "BRAIN_SKIP", "BRAIN_BIG_COMMIT", "CLAUDE_PROJECT_DIR"):
            self.env.pop(k, None)
        self.sh("git", "init", "-q", "-b", "main")
        self.sh("git", "add", "-A")
        self.sh("git", "commit", "-qm", "init")  # hooks not active yet
        self.brain("init")  # enables core.hooksPath=.githooks
        self.bdir = self.repo / ".brain"

    def feature(self, name="feat/x", agent="a1", files=("src",)):
        """Feature worktree with a claim; returns its path."""
        wt = self.tmp / name.replace("/", "-")
        self.sh("git", "worktree", "add", "-q", str(wt), "-b", name)
        args = ["claim", f"work on {name}", "--agent", agent]
        if files:
            args += ["--files", *files]
        self.sh(str(wt / "scripts" / "brain"), *args, cwd=wt)
        return wt

    def write(self, wt, rel, n_lines):
        p = wt / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"line {i}\n" for i in range(n_lines)))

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


class BrainTest(BrainCase):
    def test_init_creates_orphan_branch_worktree(self):
        self.assertTrue((self.bdir / "BRAIN.md").exists())
        # orphan: brain branch shares no history with main
        r = self.sh("git", "merge-base", "main", "brain", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(str(self.repo / ".brain"), self.brain("path").stdout)
        # nested brain/worktrees never show up as untracked in the main checkout
        (self.repo / ".worktrees").mkdir()
        (self.repo / ".worktrees" / "junk").write_text("x")
        self.assertEqual(self.sh("git", "status", "--porcelain").stdout, "")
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

    # ---------------------------------------------------------- commit discipline
    def test_precommit_blocks_main(self):
        (self.repo / "x.txt").write_text("x\n")
        self.sh("git", "add", "x.txt")
        r = self.sh("git", "commit", "-qm", "x", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no direct commits on `main`", r.stderr)
        self.sh("git", "commit", "-qm", "x", env={"BRAIN_SKIP": "1"})

    def test_merge_commit_on_main_allowed_direct_commit_blocked(self):
        wt = self.feature(files=("shared.txt",))
        (self.repo / "shared.txt").write_text("base\n")
        self.sh("git", "add", "shared.txt")
        self.sh("git", "commit", "-qm", "base", env={"BRAIN_SKIP": "1"})
        (wt / "shared.txt").write_text("feature\n")
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "feature side", cwd=wt)
        (self.repo / "shared.txt").write_text("main side\n")
        self.sh("git", "commit", "-qam", "main side", env={"BRAIN_SKIP": "1"})
        r = self.sh("git", "merge", "-q", "feat/x", check=False)
        self.assertNotEqual(r.returncode, 0)  # conflict
        (self.repo / "shared.txt").write_text("resolved\n")
        self.sh("git", "add", "shared.txt")
        self.sh("git", "commit", "-qm", "Merge feat/x")  # integrator resolution passes
        (self.repo / "y.txt").write_text("y\n")
        self.sh("git", "add", "y.txt")
        r = self.sh("git", "commit", "-qm", "y", check=False)
        self.assertIn("no direct commits on `main`", r.stderr)
        self.assertIn("humans only", r.stderr)

    def test_precommit_requires_claim(self):
        wt = self.tmp / "unclaimed"
        self.sh("git", "worktree", "add", "-q", str(wt), "-b", "feat/unclaimed")
        self.write(wt, "src/a.py", 3)
        self.sh("git", "add", "-A", cwd=wt)
        r = self.sh("git", "commit", "-qm", "a", cwd=wt, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no active claim", r.stderr)

    def test_small_commit_passes_and_updates_claim_in_realtime(self):
        wt = self.feature()
        p = self.bdir / "BRAIN.md"
        p.write_text(p.read_text().replace("] 20", "] 19", 1))  # backdate claim
        self.sh("git", "commit", "-qam", "backdate", cwd=self.bdir)
        self.write(wt, "src/a.py", 10)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "Add loader stub", cwd=wt)
        sha = self.sh("git", "rev-parse", "--short", "HEAD", cwd=wt).stdout.strip()
        line = [l for l in self.text().splitlines() if "@a1" in l][0]
        self.assertIn(f"last: {sha} Add loader stub", line)
        self.assertNotIn("] 19", line)  # activity refreshed the timestamp
        self.write(wt, "src/b.py", 2)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "Add parser stub", cwd=wt)
        line = [l for l in self.text().splitlines() if "@a1" in l][0]
        self.assertIn("Add parser stub", line)
        self.assertEqual(line.count("last: "), 1)  # replaced, not appended
        self.assertIn("progress feat/x", self.sh("git", "log", "-1", "--format=%s", cwd=self.bdir).stdout)
        # hook env must not leak: feature tree clean, no brain commits on the feature branch
        self.assertEqual(self.sh("git", "status", "--porcelain", cwd=wt).stdout, "")
        self.assertEqual(self.sh("git", "status", "--porcelain", cwd=self.bdir).stdout, "")
        self.assertNotIn("brain:", self.sh("git", "log", "--format=%s", "feat/x", cwd=wt).stdout)

    def test_commit_dash_a_uses_temp_index(self):
        wt = self.feature()
        self.write(wt, "src/a.py", 1)
        self.sh("git", "add", "-A", cwd=wt)
        self.sh("git", "commit", "-qm", "a", cwd=wt)
        self.write(wt, "src/a.py", 400)  # unstaged modification; `commit -a` stages it via temp index
        r = self.sh("git", "commit", "-qam", "big", cwd=wt, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("commit too big", r.stderr)

    def test_big_commit_blocked_unless_reasoned(self):
        wt = self.feature()
        self.write(wt, "src/big.py", 400)
        self.sh("git", "add", "-A", cwd=wt)
        r = self.sh("git", "commit", "-qm", "big", cwd=wt, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("commit too big", r.stderr)
        self.sh("git", "commit", "-qm", "big", cwd=wt, env={"BRAIN_BIG_COMMIT": "generated fixture"})

    def test_too_many_files_blocked_but_lockfiles_exempt(self):
        wt = self.feature()
        for i in range(13):
            self.write(wt, f"src/f{i}.py", 1)
        self.sh("git", "add", "-A", cwd=wt)
        self.assertNotEqual(self.sh("git", "commit", "-qm", "many", cwd=wt, check=False).returncode, 0)
        self.sh("git", "reset", "-q", cwd=wt)
        self.write(wt, "src/uv.lock", 5000)
        self.sh("git", "add", "src/uv.lock", "src/f0.py", cwd=wt)
        self.sh("git", "commit", "-qm", "lock", cwd=wt)

    def test_commit_into_other_agents_claim_blocked(self):
        self.feature("feat/a", "a1", ("src/data",))
        wt = self.feature("feat/b", "a2", ("src/model",))
        self.write(wt, "src/data/x.py", 2)
        self.sh("git", "add", "-A", cwd=wt)
        r = self.sh("git", "commit", "-qm", "x", cwd=wt, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("claimed by another agent", r.stderr)
        self.assertIn("@a1", r.stderr)

    def test_outside_own_claim_warns_only(self):
        wt = self.feature(files=("src",))
        self.write(wt, "docs/n.md", 2)
        self.sh("git", "add", "-A", cwd=wt)
        r = self.sh("git", "commit", "-qm", "docs", cwd=wt)
        self.assertIn("outside your claimed paths", r.stderr)

    def test_stop_hook_forces_small_commits_and_claims(self):
        stop = lambda wt: self.sh(str(wt / "scripts" / "brain"), "hook-stop", cwd=wt,
                                  input="{}", check=False)
        wt = self.feature()
        self.assertEqual(stop(wt).returncode, 0)  # clean tree
        self.write(wt, "src/a.py", 50)
        self.assertEqual(stop(wt).returncode, 0)  # small uncommitted work is fine
        self.write(wt, "src/b.py", 400)
        r = stop(wt)
        self.assertEqual(r.returncode, 2)
        self.assertIn("too big", r.stderr)
        # CLAUDE_PROJECT_DIR is honored
        r = self.sh(str(self.repo / "scripts" / "brain"), "hook-stop", input="{}", check=False,
                    env={"CLAUDE_PROJECT_DIR": str(wt)})
        self.assertEqual(r.returncode, 2)
        # dirty but unclaimed
        wt2 = self.tmp / "unclaimed"
        self.sh("git", "worktree", "add", "-q", str(wt2), "-b", "feat/unclaimed")
        self.write(wt2, "z.py", 1)
        r = stop(wt2)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no claim", r.stderr)
        # dirty main
        self.write(self.repo, "m.py", 1)
        r = stop(self.repo)
        self.assertEqual(r.returncode, 2)
        self.assertIn("never work on main", r.stderr)

    def test_stop_hook_uses_session_cwd_not_project_root(self):
        wt = self.feature()
        self.write(self.repo, "src/huge.py", 400)  # someone else's mess in the main checkout
        r = self.brain("hook-stop", input=json.dumps({"cwd": str(wt)}), check=False,
                       env={"CLAUDE_PROJECT_DIR": str(self.repo)})
        self.assertEqual(r.returncode, 0)  # my worktree is clean
        self.write(wt, "src/mine.py", 400)
        r = self.brain("hook-stop", input=json.dumps({"cwd": str(wt)}), check=False,
                       env={"CLAUDE_PROJECT_DIR": str(self.repo)})
        self.assertEqual(r.returncode, 2)

    def test_claim_rejects_agent_branch_mismatch(self):
        self.sh("git", "branch", "feat/other")
        r = self.brain("claim", "t", "--files", "a", "--agent", "feat/other", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("own worktree", r.stderr)
        self.brain("claim", "t", "--files", "a", "--agent", "feat/other", "--branch", "feat/other")
        r = self.brain("claim", "t2", "--files", "b", "--agent", "plain-name")
        self.assertIn("on branch main", r.stderr)

    def test_precommit_blocks_when_brain_over_budget(self):
        wt = self.feature()
        self.brain("replace-section", "Snapshot", input="".join(f"- f{i}\n" for i in range(300)))
        self.write(wt, "src/x.py", 1)
        self.sh("git", "add", "-A", cwd=wt)
        r = self.sh("git", "commit", "-qm", "x", cwd=wt, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("budget", r.stderr)

if __name__ == "__main__":
    unittest.main()
