# Typed Multi-Agent Swarm

A swarm that orchestrates agents instead of trusting a fragile single
agent: a Researcher → Coder → Reviewer → QA topology, typed state passed
between agents and validated at every handoff, consensus voting when
reviewers disagree, and a supervisor that retries, replaces, or
escalates, never silently drops.

It formalises the Spark's existing good-cop / bad-cop topology (Muse
drafts, glimmer reviews, Nitish final) with typed state and voting. The
roles and models below are the real ones from `team/roles/*.md` and
`team/team-workflow.md`; adopting this library into the live workflow is
a separate decision, not part of this project.

Stdlib-only Python, no services, no models. The demo and tests run on
deterministic stub agents, so the project works and is tested with no
model running.

## How it works

### Topology and roles

Default topology: `RESEARCH → CODE → REVIEW → QA`, then the supervisor
marks the run approved, ready for Nitish, the final human gate (as in
the real workflow, the human approves delivery, not code).

| Role | Real Spark model (team/roles/*.md) | Job in the swarm |
|---|---|---|
| Researcher | qwen3.8 | Survey the problem first; appends `research_notes` |
| Coder | qwen3-coder:30b | Write the code; sets `code` (diff-first, tests included) |
| Reviewer | muse-glimmer (fallback qwen3.6) | Read-only review; casts one vote per round, never its own code |
| QA | qwen3.8 + deterministic test runner | Run checks; sets `qa_passed` + `qa_notes`, pass/fail verdict |
| Designer | Material 3 guidance (no model) | UI/UX notes; optional `DESIGN` stage in a custom topology |
| Supervisor | (this library) | Routes, validates, tallies, retries/replaces/escalates |

Any topology is allowed (e.g. add `DESIGN`, drop `QA`), as long as it
is possible: the schema requires research before review/QA, so the
supervisor rejects a topology that reviews without researching, at
construction time, with a clear error.

### Typed state

`SwarmState` is a frozen dataclass with declared fields and types
(`task_id`, `task`, `stage`, `research_notes`, `code`, `review_votes`,
`verdict`, `correction_round`, `attempts`, `handoffs`, `qa_notes`,
`qa_passed`, `errors`, `outcome`). The supervisor validates it after
**every** agent returns, before anything else sees it. Validation
checks types strictly (a `bool` is not an `int`, `code` must be a
string or `None`) plus stage gates:

- `REVIEW` / `QA` require research notes and code, so nothing is
  reviewed before it is researched and written.
- `DONE` requires verdict APPROVE and outcome APPROVED.
- `ESCALATED` requires outcome ESCALATED and at least one recorded
  error, so an escalation is never silent.

Agents fill in only their own fields and return a new state via
`evolve()` (which validates). They must not change `stage` /
`verdict` / `outcome` and must not mutate their input. The supervisor
owns transitions and treats a violation as an agent failure.

**Why not Pydantic?** The source project names Pydantic, but Pydantic
is not installed on the Spark (checked 2026-11-20) and this project
installs nothing new. The same guarantees are implemented explicitly
in `swarm/state.py` (`validate_state`, `state_to_dict` /
`state_from_dict`, which reject missing, unknown, and wrong-typed
fields). If Pydantic lands on the Spark later, `validate_state` is
the one place to swap.

### Consensus voting

- Majority wins: more APPROVE than REQUEST_CHANGES approves, and vice
  versa. Every vote (voter, verdict, reason, round) is recorded on the
  state and in the run's audit trail.
- Tie: the supervisor breaks it with its configured `tie_breaker`
  (default REQUEST_CHANGES, the conservative, bad-cop default: a
  split review does not ship). The tie-break is recorded, not silent.
  With no tie-breaker configured, a tie escalates.
- A REQUEST_CHANGES verdict, from review or from a QA failure,
  loops back to the coder, up to `max_correction_rounds` (3, matching
  the real team's reviewer rule), then escalates.

### Supervisor failure handling

- An agent that raises, returns an invalid state, changes the stage,
  or returns without doing its job is a failed attempt. The supervisor
  retries it up to `max_attempts`, then tries the next agent in the
  role's pool ("replace").
- If a pool is exhausted, or review quorum (`min_reviewers` votes)
  is not met, the run **escalates**: stage ESCALATED, outcome
  ESCALATED, reason in `state.errors` and in the audit trail, returned
  as a `RunResult`. The caller sees it; nothing vanishes.
- A reviewer that fails is skipped (recorded) as long as quorum is
  still met.

Every handoff, vote, tally, retry, replacement, correction and
escalation is recorded in `RunResult.events`, in order.

### Swappable agents

An agent is any callable `agent(state) -> state` with `role` and
`name`. The supervisor takes a pool of agents per role, so a
deterministic stub and a real local-model call are interchangeable.
`swarm/agents.py` ships the stubs (`DeterministicResearcher`,
`DeterministicCoder`, `DeterministicReviewer`, `DeterministicQA`,
`DeterministicDesigner`), failure injectors (`FlakyAgent`,
`AlwaysFailingAgent`, `MalformedAgent`, `StageBreakingAgent`), and
`ModelBackedAgent`, which wraps an injected `call_fn(prompt, state)
-> str` plus a role-specific `apply_fn`. `swarm/ollama.py` provides a
stdlib-urllib Ollama client (local Ollama endpoint) for the production
`call_fn`. No model is called by the demo or the tests.

## Run the demo

```bash
python demo/swarm_demo.py
```

Task in all scenes: write and review a small `is_prime(n)` function.
Writes the transcript to `demo/evidence.txt`.

- Scene 1: happy path: researcher → coder → two approving reviewers
  → QA passes → APPROVED.
- Scene 2: disagreement: reviewers split 1-1, the supervisor's
  tie-break requests changes, the coder revises (bool-input guard),
  round 2 both approve → APPROVED.
- Scene 3: malformed handoff: the first coder returns `code=123`
  (an int). The supervisor rejects the handoff, uses the replacement
  coder, and the run still completes → APPROVED.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

Covers: state-schema validation (valid passes; missing / wrong-typed /
unknown fields rejected; stage gates); voting (majority, ties,
tie-breaks, round filtering, vote recording); topology routing (order,
custom topologies, impossible topologies rejected); supervisor failure
handling (retry, replace, malformed and stage-breaking agents,
quorum, correction rounds, QA failure loop-back, tie escalation);
end-to-end runs with stub agents, including audit-trail and
serialisation checks.

## Layout

```
swarm/
    __init__.py     # public API
    errors.py       # SwarmError, StateValidationError, AgentFailedError, ...
    state.py        # Role/Stage/Verdict/Outcome, SwarmState, validate_state,
                    #   evolve, state_to_dict / state_from_dict
    voting.py       # tally_votes, Tally
    agents.py       # Agent contract, deterministic stubs, failure injectors,
                    #   ModelBackedAgent
    ollama.py       # stdlib Ollama client (local only, unused by tests/demo)
    supervisor.py   # Supervisor, Topology, RunResult, RunEvent
demo/
    swarm_demo.py   # 3-scene demo (happy path / disagreement / malformed)
    evidence.txt    # transcript of the last verified demo run
tests/
    test_state.py       # schema validation, stage gates, serialisation
    test_voting.py      # majority, ties, tie-breaks, recording
    test_topology.py    # routing order, custom topologies, rejections
    test_supervisor.py  # retry/replace/escalate, quorum, correction rounds
    test_end_to_end.py  # full runs, audit trail, serialisation
```

## Adoption: live-model proof (1 Dec 2026)

Proven as a tested library with live local models (adoption 1 Dec 2026).
Frozen eval (`eval/`): 12 cases, dev 6/6 and holdout 6/6, each split
scored once (see `eval/EVAL.md`,
`eval/results-2026-12-01T072417Z.json` and
`eval/results-2026-12-01T073602Z.json`). Roles ran on the real models:
researcher `qwen3:8b`, coder `qwen3-coder-gate5:30b-a3b-q8_0`, reviewer
`muse-glimmer:30b-q4_K_M-dflash`, QA `qwen3:8b` notes plus the Sandboxed
Code Executor as the deterministic test runner. Every model call used
`keep_alive=0` so each model unloads before the next loads.

Three small library changes came out of the live runs: `ollama_generate`
takes a `keep_alive` argument; `ModelBackedAgent` now shows a revising
agent the latest review votes and QA notes, so a correction round is not
blind; and the default Ollama endpoint moved to loopback. All three are backwards compatible; the 72 unit tests still
pass, and the dev split was re-run on the new default.

Not wired into a live workload: the real coding workload, the
autonomous coding loop, is a single-error, single-patch, build-authoritative
fixer, and a guessing reviewer in front of the authoritative Gradle build
would cost attempts without adding a verdict the build does not already
give. The swarm stays a proven library until a real multi-stage coding
task appears; the wire-in is a separate decision for later.

## What it is not (v1 limits)

- Live-model runs proven 1 Dec 2026 (see `eval/`): the demo and tests
  still use deterministic stubs, but `ModelBackedAgent` +
  `swarm/ollama.py` have now run against real Ollama models end to end.
- Stages run sequentially; reviewers vote sequentially. No parallel
  agent execution.
- No persistence: runs are in-memory. (The durable agent state machine's
  checkpointing is the natural complement, not built in here.)
- No Pydantic: explicit stdlib validation instead (see above).
- The supervisor is not wired into the live team workflow
  (`team/roles/*.md`, `team/team-workflow.md` are untouched). That is
  a separate decision for later.
- Votes are one-per-reviewer-per-round; there is no weighted voting,
  no reviewer reputation, and no human-in-the-loop pause (the async approval gate's
  territory).
