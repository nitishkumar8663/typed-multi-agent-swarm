# Frozen eval: Typed Multi-Agent Swarm, live-model adoption

FROZEN 2026-12-01. Do not edit after freezing: any change to the cases,
the scorer, or the pass thresholds invalidates the adoption result. If a
case is found broken (ambiguous task, wrong expected value), record a
dated freeze amendment at the bottom of this file BEFORE the holdout run,
with the reason. Harness prompts and library code may be tuned on dev
only; the holdout runs once, and a holdout failure is reported, not
tuned away.

## What this proves

The library (v1) was tested with deterministic stub agents only. Its
README states the open limit: no run against a real Ollama model had
been exercised yet. This eval proves `ModelBackedAgent` + `swarm/ollama.py`
against live local models, through the supervisor, end to end.

## Live models (exact Ollama names)

| Role | Model |
|---|---|
| Researcher | `qwen3:8b` |
| Coder | `qwen3-coder-gate5:30b-a3b-q8_0` |
| Reviewer | `muse-glimmer:30b-q4_K_M-dflash` |
| QA | `qwen3:8b` notes + deterministic test runner (Sandboxed Code Executor) |

Every model call uses `keep_alive: 0`: the coder (32 GB) and the reviewer
(19 GB) cannot both stay resident in the 43 GB free, so each unloads as
soon as its call returns (the autonomous coding loop already proved this
pattern). Timeouts: coder/reviewer 300 s, researcher/QA 180 s.

## Supervisor settings (fixed for all cases)

Default topology RESEARCH -> CODE -> REVIEW -> QA, `max_attempts=2`,
`max_correction_rounds=3`, `tie_breaker=REQUEST_CHANGES`, `min_reviewers=1`.

## Cases

12 cases in `cases.py`: 6 dev, 6 holdout. Each case: a small Python
function to write (or fix), hidden tests the coder never sees, and an
expected outcome.

| id | split | kind | expected |
|---|---|---|---|
| dev-01-is-prime | dev | write `is_prime` | APPROVED |
| dev-02-reverse-words | dev | write `reverse_words` | APPROVED |
| dev-03-count-vowels | dev | write `count_vowels` | APPROVED |
| dev-04-fix-sum-of-squares | dev | fix a buggy function | APPROVED |
| dev-05-escalate-stub-reviewer | dev | reviewer always REQUEST_CHANGES | ESCALATED |
| dev-06-retry-flaky-researcher | dev | researcher fails once, then works | APPROVED + retry seen |
| hold-01-flatten | holdout | write `flatten` | APPROVED |
| hold-02-word-count | holdout | write `word_count` | APPROVED |
| hold-03-binary-search | holdout | write `binary_search` | APPROVED |
| hold-04-merge-sorted | holdout | write `merge_sorted` | APPROVED |
| hold-05-escalate-stub-reviewer | holdout | reviewer always REQUEST_CHANGES | ESCALATED |
| hold-06-retry-flaky-coder | holdout | coder fails once, then works | APPROVED + retry seen |

The escalate cases use a deterministic stub reviewer (always
REQUEST_CHANGES) with a live coder, so the escalation comes from the
supervisor exhausting its 3 correction rounds, not from model quality.
The retry cases wrap one live role in `FlakyAgent(fail_times=1)`.

## Scorer (fixed, in `run_eval.py`)

- Approve-expected case: PASS only if the run outcome is APPROVED **and**
  an independent sandbox re-run of the final `state.code` against the
  case's hidden tests passes. The scorer never trusts the swarm's own QA
  verdict alone.
- Escalate-expected case: PASS only if the run outcome is ESCALATED and
  the recorded reason contains "correction round" (escalation for the
  right reason, not a crash).
- Retry case: PASS additionally requires a `retry` event for the flaky
  role in the run's audit trail (proves the retry actually happened).
- QA's verdict inside the run comes from the deterministic test runner
  (the Sandboxed Code Executor runs the hidden tests); the QA model's
  reply supplies `qa_notes` only. If the sandbox is unavailable, the
  case FAILS loudly; it never passes on a skipped check.

## Pass threshold

GO = 6/6 dev AND 6/6 holdout. Anything else is NO-GO; the runner exits
0 only on GO and prints the per-case lines and the split totals.

## Runner

`python3 eval/run_eval.py`, run from the project directory under the
resource manager so the heavy model loads are vetted, e.g.:

```
../../team/resource-manager/rm run --job swarm-eval --need-mem 32 \
  --model qwen3-coder-gate5:30b-a3b-q8_0 --ttl 7200 \
  python3 eval/run_eval.py
```

## Freeze amendments

(none)
