# tcn-alpha Roadmap: running the phases with concurrent agents

> Status: v1, 2026-12-17. This page covers **how and when** agents work in parallel, and how each finished
> piece hands off to the next. *What* is being built is in `docs/PLAN.md` (phases, model, gates) and
> `docs/smc-spec.md` (detector rules).

## 1. Sources of truth

| What | Where | Changes by |
|---|---|---|
| Work packages (WPs), their dependencies, blocking decisions, claim paths | `docs/roadmap.toml`, read from **main** | PR to main (planning change) |
| Live WP status, handoff notes, settled decisions | `roadmap-state.json` on the `brain` branch | `scripts/brain wp …` / `decide --key` only |
| Claims, messages, contracts | `BRAIN.md` | `scripts/brain` only |

Every branch reads the same plan, because the roadmap is always loaded from `main`. Status is shared instantly through the brain.
`scripts/brain wp list` shows every WP's status, `wp list --ready` shows what can start right now, and `wp waves` shows the concurrency plan.

## 2. Roles

| Role | Who | Does |
|---|---|---|
| **User** | you | Settles decisions (`D1–D8`, `Q2–Q4`) and approves every gate (`G*`, `H.1`). Nothing else may approve a gate. |
| **Integrator** | one lead session at a time | Merges reviewed WP branches into main (tests green), then runs `wp merged`, which triggers the handoff. Keeps main green. Doesn't write feature code in the same session. |
| **Lane agent** | one session per active WP | Runs `wp start`, works in its own worktree/branch, commits small, then runs `wp done "<handoff note>"`. |
| **Subagents** | spawned by a lane agent or the lead | Parallel research, or writing disjoint files inside the parent's claim. Only the parent commits and writes the brain (AGENTS.md § Subagents). |

## 3. Lanes

A lane is a stream of WPs one agent can carry in order. Keeping one agent per lane preserves context between WPs.

| Lane | WPs (in order) | Notes |
|---|---|---|
| data | P0.1 → P0.2 → P0.3 → P0.5 · P0.4 → P0.6 · P0.7 | P0.4 (bars) and P0.7 (news) can split off to a second agent |
| validation | P0.8 → P3.2 · P3.1 → P3.3 → P3.4 | Pure code on synthetic data, so it starts on day one |
| detectors (framework) | P1.0, P1.1 | P1.0 unlocks four detector lanes at once |
| detectors-time | P1.A | |
| detectors-levels | P1.B → P1.E2 | |
| detectors-structure | P1.C1 → P1.C2 → P1.C3 · P1.E3 | Critical path of phase 1 |
| detectors-imbalance | P1.D1 → P1.D2 → P1.E1 | P1.D1 also feeds P1.C2 |
| backtest | P2.1 → P2.2 | |
| labels | P2.3 → P2.4 | Starts only after G1 |
| research | P2.6 · P2.5 → P2.7 · P5.1 · S.1 | Every run goes through the trial log (P3.1) |
| models / models-gbm / models-net | P4.1 → P4.2 ∥ P4.3 → P4.4 → P4.5 | |
| infra | P4.6 | Any time after P3.2 |
| live | L.1 → L.2 → L.3 → P6.1 → P7.1 | Starts after P1.0, long before it's needed |

## 4. When: concurrency waves

Output of `scripts/brain wp waves` (a WP can start in wave *n* once everything in earlier waves that it depends on has merged):

```
wave  0: H.1                                   ← user: merge pending branches
wave  1: P0.1                                  ← scaffold (in progress on feat/data)
wave  2: P0.2  P0.4  P0.7  P0.8  P3.1          5 parallel
wave  3: P0.3  P3.2  P3.3  P1.0  P1.1          5 parallel
wave  4: P0.5  P0.6  P3.4  P1.A  P1.B  P1.C1  P1.D1  P1.D2  P4.6  L.1    ← peak: 10 parallel
wave  5: G0  G3  P1.C2  P1.E2  P1.E3
wave  6: P1.C3  P1.E1  P2.1
wave  7: G1  P2.2  P2.6
wave  8: P2.3  L.2
wave  9: P2.4  L.3
wave 10: P2.5  P2.7
wave 11: G2                                    ← premise go / pivot / stop
wave 12: P4.1
wave 13: P4.2  P4.3
wave 14: P4.4  P4.5
wave 15: G4
wave 16: P5.1  S.1                             ← holdout opened once
wave 17: G5 → 18: P6.1 (2–3 months) → 19: G6 → 20: P7.1 → 21: G7
```

**Recommended staffing:**

| Stage | Agents | Why |
|---|---|---|
| Waves 1–3 (now) | **3**: data, validation, detector framework (+ news split off from data) | Bars (P0.4) are the main fan-out point. Validation needs no data at all. |
| Waves 4–6 | **5–6**: one per detector lane + data finishing QA + validation finishing P3.4. Live (L.1) gets its own agent if there's capacity. | Peak parallelism. Detector lanes touch disjoint files (`src/tcn_alpha/smc/<name>.py`). |
| Waves 7–10 | **3–4**: labels, backtest, research, live | Narrows to the setup → label → baseline chain |
| Waves 12–16 | **2–3**: GBM and net in parallel, then ensemble | Modal runner (P4.6) is already built by now |
| Waves 17+ | **1** live agent + integrator | Mostly waiting on real time |

**Critical path:** P0.1 → P0.4 → P1.0 → P1.D1/P1.C1 → P1.C2 → P1.C3 → G1 → P2.3 → P2.4 → P2.5/P2.7 → G2 → models → G4 → holdout → practice.
Anything that shortens it has priority, especially **user decisions D2 and D4**, which gate P1.C2. The decisions table (§7) gives the order to settle them in.

## 5. Handoff protocol

```
 ready ──wp start──► active ──wp done "<note>"──► review ──(integrator merges)──wp merged──► done
                       │                              │                                    │
                claim + worktree               MERGE REQUEST to            claim → Recently Done;
                (wp/<id>, .worktrees/<id>)     @integrator                 HANDOFF broadcast: "now ready: …"
```

1. **Pick:** `scripts/brain wp list --ready`, then `scripts/brain wp show <id>`. `show` prints the handoff notes of the WP's dependencies, so read them first.
2. **Start:** `scripts/brain wp start <id> --agent <you>` claims the WP's paths and creates `.worktrees/<id>` on branch `wp/<id>` from main. `cd` there.
3. **Work:** follow AGENTS.md (small commits; the post-commit hook keeps your progress live in the brain).
4. **Publish contracts before handoff.** If your WP defines a schema or interface (bars, event record, broker interface, split definition, trial-log API), rewrite brain **Contracts** and `msg --to all` *as soon as the interface is stable*, not at the end. Dependents can then start coding against it.
5. **Hand off:** `scripts/brain wp done <id> "<handoff note>"`. The note is what the next agent reads, so it must cover:
   - **what exists:** modules and entry points; **how to use it** (one example call)
   - **contract:** a pointer to the Contracts line it published or changed
   - **known gaps / follow-ups**, and anything a dependent must *not* assume
6. **Integrate:** the integrator reviews, runs the full test suite, merges `wp/<id>` into main, then runs `scripts/brain wp merged <id>`. The script refuses unless the commit is really on main. Then it closes the claim and broadcasts **HANDOFF <id> merged → now ready: …** with the note.
7. **Unlocks without merges:** `scripts/brain decide --key D3 "…"` (a user decision) and `scripts/brain wp approve G1 --note "…"` (user gate approval) broadcast the WPs they unlock in the same way.

Rules:
- A WP counts as done only when it's **on main**, because dependents branch from main.
- Never `wp start --force` without the user's go-ahead, and always pass `--reason "<who allowed it>"`. Forced starts are recorded.
- Only run `wp approve` when the user explicitly approved that gate in conversation. Put their words in `--note`.

## 6. Gates

Gates are the user's checkpoints (PLAN §6). **Code for a later phase may start before an earlier gate is approved**, so concurrency isn't wasted. But any WP that *consumes gated results* (real-data conclusions) lists the gate in its `deps`: the cost model needs G0, setups need G1, models need G2 and G3, and the holdout needs G4. This is the one structural change from PLAN, which ran phases strictly one after another.

## 7. Decisions: when each is needed

| Settle by | Key | Unblocks |
|---|---|---|
| **Now** | Q2 data split / sealed holdout | P0.8, which the whole harness depends on. Phase 0 analysis must not look at holdout years. |
| **Now** | D3 mid vs bid/ask · D5 day boundary | P0.4 bars. *The data agent is already building bars, so confirm its choices.* |
| Before wave 4 | D7 killzones · D4 swing scales/CHoCH | P1.A, P1.B, P1.C1 |
| Before wave 5 | D2 wick vs close · D6 sweep lag · D1 OB definition · D8 breakers/OTE | P1.C2, P1.D2, P1.E1, P1.E2, P1.E3 |
| Before L.2 | Q3 account/risk · Q4 kill criteria | live execution |

Record each one with `scripts/brain decide --key <K> "<choice and why>"`. Also update `docs/smc-spec.md` §9 when a D-decision lands.

## 8. Changes to PLAN ordering (for user approval)

1. **The holdout is defined in phase 0 (P0.8), not phase 3.** Otherwise phase 2 baselines would look at holdout years.
2. **The phase 3 harness runs from wave 2.** The phase 2 experiments fit models, so the trial log (P3.1) must exist before they run.
3. **The live track starts right after the detector framework (L.1 after P1.0).** It tests the one-code-path rule early, and keeps 2–3 months of practice trading from waiting on engineering.
4. **Gates block consumers of results, not code** (§6).

## 9. State at time of writing

- The primary data source is now **OANDA S5 bid/ask** (on feat/data; not yet recorded as a brain decision).
- `claude-plan` is doing P0.1–P0.4 on `feat/data` (scaffold, OANDA client, decode, bars). Its claim covers all of `src/tcn_alpha`, and it has been asked to narrow it so other lanes can claim subpackages.
- H.1 (merge pending branches into main) is waiting for the user.
