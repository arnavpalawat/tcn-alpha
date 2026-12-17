# AGENTS.md — tcn-alpha

Every agent (Claude Code, Codex, subagents, cloud sessions) works here like a SWE on a team:
its own branch, shared knowledge, explicit hand-offs. The shared knowledge is **the brain**.

## The brain (read first, always)

`BRAIN.md` is one living file holding everything a new agent needs: what the project is right now,
current schemas/contracts, who is working on what, open messages, decisions, and recently shipped work.

- It lives on the orphan `brain` branch, checked out as its own worktree (`scripts/brain path`).
  Every branch's agents share **the same physical file**, so you see other agents' updates instantly.
- **Never edit BRAIN.md by hand.** All writes go through `scripts/brain`, which locks, commits, and
  (if an upstream is set) syncs it. Hand edits race with other agents.
- It has a hard **line budget (250)**. It shrinks itself mechanically (stale claims, old messages,
  old done items → `archive/`). If it's still over budget, *you* must compact it semantically
  (see "Compaction" below). The archive is greppable but is never auto-loaded.

Setup (once per clone): `scripts/brain init`

## Protocol

**1. Start of session**
- Read the brain: `scripts/brain read` (Claude Code gets it automatically via the SessionStart hook).
- Check your messages: `scripts/brain inbox --agent <you>`.
- Search before building: if Recently Done, Active Work, or Contracts already cover your task,
  reuse it, or message the owner. Don't redo it.

**2. Claim before you work**
```sh
scripts/brain claim "build OHLCV loader" --files src/data/ tests/data/ --agent <you>
# prints a claim id, e.g. w-3f2a
```
- The claim fails (exit 3) if your files overlap another agent's claim. Resolve it with
  `scripts/brain msg`, narrow `--files`, or use `--force` only if the overlap is deliberate and
  you've messaged the other agent.
- Identity: `--agent` (or `BRAIN_AGENT`), default = your branch name. Use one agent per branch.
- Run `scripts/brain` **from your own worktree**. Your branch is taken from your current directory,
  and the hooks enforce rules per branch. Running it from someone else's checkout misattributes your claim.

**3. Work on your own branch, in your own worktree**
```sh
git worktree add .worktrees/<slug> -b feat/<slug> main   # run from the tcn-alpha root; .worktrees/ is git-ignored
```
- Never work directly on `main`. Keep commits atomic and feature-scoped (see your global rules).
- Stay inside your claimed paths. If you need to change something outside them, especially a
  contract, message the owner first and don't edit their files.

**3a. Commit small, commit often (enforced)**

Commit each small, coherent unit (one feature, fix, or refactor step) as soon as it works and its
tests pass. Don't let work pile up. Hooks enforce this:

| Hook | Blocks when… |
|---|---|
| git `pre-commit` | committing on `main`/`master` · no claim for this branch · staged files fall in **another agent's** claim · commit > **300 changed lines** or > **12 files** (lockfiles/binaries excluded) · brain over budget |
| Claude Code `Stop` | you'd end a turn with uncommitted work that's over the size limit, unclaimed, or on `main` |

- Staging files outside your own claim only warns. Widen your claim if it's intentional.
- If a commit genuinely can't be split (generated fixture, vendored file), use
  `BRAIN_BIG_COMMIT="<reason>" git commit …`. Limits: `BRAIN_MAX_LINES`, `BRAIN_MAX_FILES`.
- `BRAIN_SKIP=1` bypasses every check. It's for humans only, never agents.

**3b. Realtime brain updates (automatic)**

Every commit runs the git `post-commit` hook, which rewrites your claim line in Active Work to
`… · last: <sha> <subject>` and refreshes its timestamp. Other agents see your progress live,
and active claims don't expire as stale (expiry = 72h with no commits). You don't do anything for this,
but good commit subjects matter because they *are* your status report. Things a commit can't
convey (contract changes, decisions, blockers) still need `msg` / `decide` / `replace-section`
right away, not at the end of the task.

**4. Communicate through the brain**
| When | Command |
|---|---|
| You need something from another agent | `scripts/brain msg --to <agent> "…"` (`--to all` to broadcast) |
| You handled a message | `scripts/brain ack <m-id> --reply "…"` |
| You made a choice others must follow | `scripts/brain decide "X because Y" [--supersedes d-id]` |
| You changed or added a schema, interface, or data format | rewrite **Contracts** (below) **and** `msg --to all` |
| The project's shape changed | rewrite **Snapshot** |

Rewrite a free-text section:
```sh
scripts/brain read Contracts > /tmp/c.md   # edit the copy
scripts/brain replace-section Contracts --archive-old < /tmp/c.md
```

**5. Finish**
- `scripts/brain done <w-id> "what shipped, where, any follow-ups"`, or
  `scripts/brain release <w-id> --reason "…"` if you abandon the task.
- Before you merge or open a PR, re-read Contracts and Messages so you don't merge against a stale contract.
- **Keep `README.md` current.** Whoever merges a work package into `main` (the integrator) updates the
  README **Status** table and its `Last updated` line in the same merge. If a change alters what the model
  is or how it's run, update those README sections too.

## Subagents: parallelize by default

Spin up subagents whenever work can be split. Run independent pieces at the same time (launch them in one
message) instead of doing them one after another. You stay the lead: you split the work, brief each
subagent, check what comes back, and own the integration, the commits and the brain updates.

- **Read-only work (always delegate when it fans out):** codebase exploration, research, reading
  several files or papers, cross-checking a spec, reviewing a diff with fresh eyes.
- **Writing work (delegate when the files are disjoint):** each writing subagent gets an explicit file
  list *inside your claim* that no other subagent touches. Overlapping files → do it sequentially
  or yourself. Larger independent pieces get their own worktree and branch
  (`git worktree add .worktrees/<slug> -b feat/<slug> main`), their own `scripts/brain claim`, and the
  normal protocol. The roadmap's work packages are the natural unit for this.
- **Brief like a peer:** each subagent starts with only what you tell it. Give it the goal, the files
  and contracts to read (point to `BRAIN.md`, `docs/smc-spec.md` and so on), what's already ruled out,
  its exact scope, and the output format you want back.
- **Verify before you rely on it:** a subagent report is a claim, not proof. Run the tests, read the
  diff, and spot-check citations before you commit or record anything in the brain.
- **Single writer for shared state:** only the lead agent commits on its branch and writes to the brain
  (claims, `done`, `msg`, `decide`, `replace-section`), so subagents never race on the lock or the claim.
- **Don't spawn for trivia:** a lookup you can do in one or two tool calls is faster done directly.

## What belongs in the brain

Write what a *fresh* agent needs to avoid duplicate work and broken integrations. Nothing more.
- **Contracts**: latest version only. Use file paths plus one-line shapes, e.g.
  `bars: parquet, cols ts(utc ns), open, high, low, close, volume — src/data/schema.py`. Don't paste large code.
- **Snapshot**: at most ~20 lines. Replace it; don't append.
- Don't add logs, transcripts, TODO dumps, or anything already obvious from the code or `git log`.

## Compaction (keeping context minimal)

1. Mechanical: `scripts/brain compact`. This also runs automatically in the Claude Code Stop hook and
   the git pre-commit hook whenever the file is over budget.
2. Semantic (required if it's still over budget; the Stop hook / pre-commit will block until then):
   rewrite the bloated sections via `replace-section --archive-old`, keeping only what's still true and
   needed. Merge related decisions, drop superseded detail, and shorten the Snapshot. Then run `scripts/brain check`.

## Command reference
`scripts/brain -h` · init · path · read [section] · status · claim · done · release · msg · inbox ·
ack · decide · replace-section · compact · check
