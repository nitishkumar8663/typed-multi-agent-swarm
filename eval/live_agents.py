"""Live-model harness for the Typed Multi-Agent Swarm frozen eval.

Builds the supervisor's agent pools from real local Ollama models
behind the library's own contract (ModelBackedAgent + ollama_generate),
plus the deterministic test runner for QA. This is the harness, not
the library: role prompts, output parsing, and the sandbox check live
here so the library stays model-free.

Role wiring (models are the real ones from the README / team/roles):
  Researcher  qwen3:8b
  Coder       qwen3-coder-gate5:30b-a3b-q8_0
  Reviewer    muse-glimmer:30b-q4_K_M-dflash
  QA          qwen3:8b notes + Sandboxed Code Executor verdict

Every model call passes keep_alive=0: the coder (32 GB) and reviewer
(19 GB) cannot both stay resident in the ~43 GB free, so each unloads
when its call returns.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm import (  # noqa: E402
    DEFAULT_ENDPOINT,
    AgentFailedError,
    DeterministicReviewer,
    FlakyAgent,
    ModelBackedAgent,
    Role,
    Verdict,
    Vote,
    evolve,
    ollama_generate,
)

# Sandboxed Code Executor, same import pattern as the
# autonomous coding loop: if it cannot be imported, the deterministic
# check is unavailable and check_code() fails loudly. A case never
# passes on a skipped check.
# The executor is the sibling project whose plain name is
# "sandboxed-code-executor". Resolve it by that suffix: the numbered
# directory prefix is scaffolding and must not appear here.
_sbox_candidates = sorted(
    Path(__file__).resolve().parent.parent.parent.glob(
        "*-sandboxed-code-executor"
    )
)
if len(_sbox_candidates) != 1:
    raise RuntimeError(
        "expected one sandboxed-code-executor sibling, found "
        f"{len(_sbox_candidates)}"
    )
SBOX_DIR = str(_sbox_candidates[0])
try:
    sys.path.insert(0, SBOX_DIR)
    from sandbox.executor import (  # noqa: E402
        SandboxConfig as SboxConfig,
    )
    from sandbox.executor import execute as sbox_execute  # noqa: E402
    SBOX_AVAILABLE = True
    SBOX_IMPORT_ERROR = ""
except Exception as _sbox_err:  # noqa: BLE001 - advisory import at module level
    sbox_execute = None
    SboxConfig = None
    SBOX_AVAILABLE = False
    SBOX_IMPORT_ERROR = str(_sbox_err)

RESEARCHER_MODEL = "qwen3:8b"
CODER_MODEL = "qwen3-coder-gate5:30b-a3b-q8_0"
REVIEWER_MODEL = "muse-glimmer:30b-q4_K_M-dflash"
QA_MODEL = "qwen3:8b"

# Timeouts mirror the autonomous coding loop (300 s for the big models).
RESEARCHER_TIMEOUT = 180.0
CODER_TIMEOUT = 300.0
REVIEWER_TIMEOUT = 300.0
QA_TIMEOUT = 180.0

FORMAT_INSTRUCTIONS = {
    Role.RESEARCHER: (
        "Reply with 3-6 short bullet notes surveying how to solve this "
        "task: approach, edge cases, pitfalls. No code."
    ),
    Role.CODER: (
        "Reply with ONLY a Python code block containing the complete "
        "function, no explanation and no extra text. Put the code in a "
        "```python fenced block."
    ),
    Role.REVIEWER: (
        "Reply with exactly one line starting with VERDICT: APPROVE or "
        "VERDICT: REQUEST_CHANGES, then 1-3 short reasons, one per line. "
        "Approve only if the code is correct, complete, and handles the "
        "stated edge cases."
    ),
    Role.QA: (
        "Reply with 1-3 short notes: what you checked and any concerns. "
        "Do not write code. A deterministic test runner runs hidden tests "
        "separately; your notes are advisory."
    ),
}


def _make_call_fn(model: str, role: Role, timeout: float):
    """Ollama call with the role's format instructions and keep_alive=0."""
    extra = FORMAT_INSTRUCTIONS[role]

    def call_fn(prompt: str, state) -> str:
        return ollama_generate(
            DEFAULT_ENDPOINT, model, prompt + "\n" + extra,
            timeout=timeout, keep_alive=0,
        )

    return call_fn


def extract_code(reply: str) -> str:
    """Pull the code out of a coder reply: fenced block first, else all."""
    m = re.search(r"```python\s*\n(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*\n(.*?)```", reply, re.DOTALL)
    if m:
        return m.group(1).strip()
    return reply.strip()


def check_code(code, tests: str) -> tuple[bool, str]:
    """Run hidden tests against code inside the Sandboxed Code Executor.

    Returns (passed, detail). Raises RuntimeError if the sandbox is
    unavailable. The caller must treat that as a loud failure, never
    as a pass.
    """
    if not SBOX_AVAILABLE:
        raise RuntimeError(f"sandbox unavailable: {SBOX_IMPORT_ERROR}")
    if not isinstance(code, str) or not code.strip():
        return False, "no code to check"
    script = code.rstrip() + "\n\n" + tests.rstrip() + "\nprint('QA PASS')\n"
    result = sbox_execute(
        script,
        config=SboxConfig(cpu_seconds=10, wall_seconds=30, memory_mb=128),
    )
    if result.status == "ok" and "QA PASS" in result.stdout:
        return True, "all hidden tests passed"
    tail = (result.stdout + result.stderr).strip().splitlines()
    detail = tail[-1][:200] if tail else f"sandbox status={result.status}"
    return False, f"sandbox {result.status}: {detail}"


def _researcher_apply(reply: str, state):
    notes = reply.strip()
    if not notes:
        raise AgentFailedError("researcher reply was empty")
    return evolve(state, research_notes=[*state.research_notes, notes[:2000]])


def _coder_apply(reply: str, state):
    code = extract_code(reply)
    if not code:
        raise AgentFailedError("coder reply contained no code")
    return evolve(state, code=code)


def _reviewer_apply(reply: str, state):
    m = re.search(
        r"VERDICT:\s*(APPROVE|REQUEST_CHANGES|REQUEST CHANGES)",
        reply, re.IGNORECASE,
    )
    if not m:
        raise AgentFailedError("reviewer reply has no VERDICT line")
    verdict = (Verdict.APPROVE if m.group(1).upper() == "APPROVE"
               else Verdict.REQUEST_CHANGES)
    after = reply[m.end():].strip().splitlines()
    reason = " ".join(l.strip() for l in after if l.strip())[:300]
    vote = Vote(voter="reviewer-glimmer", verdict=verdict, reason=reason,
                round=state.correction_round + 1)
    return evolve(state, review_votes=[*state.review_votes, vote])


def _qa_apply_factory(tests: str):
    """QA apply_fn bound to one case's hidden tests."""
    def apply(reply: str, state):
        # The deterministic verdict comes from the sandbox, not the model:
        # the model's reply supplies qa_notes only.
        passed, detail = check_code(state.code, tests)
        notes = [reply.strip()[:500]] if reply.strip() else []
        notes.append(f"deterministic test runner: {detail}")
        return evolve(state, qa_notes=[*state.qa_notes, *notes],
                      qa_passed=passed)
    return apply


def build_agents(case: dict) -> dict:
    """Agent pools for one eval case, per the frozen eval definition."""
    researcher = ModelBackedAgent(
        Role.RESEARCHER, "researcher-qwen3.8",
        _make_call_fn(RESEARCHER_MODEL, Role.RESEARCHER, RESEARCHER_TIMEOUT),
        _researcher_apply,
    )
    coder = ModelBackedAgent(
        Role.CODER, "coder-gate5",
        _make_call_fn(CODER_MODEL, Role.CODER, CODER_TIMEOUT),
        _coder_apply,
    )
    if case["reviewer"] == "stub_reject":
        reviewer = [DeterministicReviewer(
            "reviewer-stub", Verdict.REQUEST_CHANGES,
            "stub reviewer: always requests changes (escalation case)")]
    else:
        reviewer = [ModelBackedAgent(
            Role.REVIEWER, "reviewer-glimmer",
            _make_call_fn(REVIEWER_MODEL, Role.REVIEWER, REVIEWER_TIMEOUT),
            _reviewer_apply,
        )]
    qa = ModelBackedAgent(
        Role.QA, "qa-qwen3.8",
        _make_call_fn(QA_MODEL, Role.QA, QA_TIMEOUT),
        _qa_apply_factory(case["tests"]),
    )
    flaky = case.get("flaky")
    if flaky:
        target = researcher if flaky["role"] == "researcher" else coder
        wrapped = FlakyAgent(target, fail_times=flaky["fail_times"])
        if flaky["role"] == "researcher":
            researcher = wrapped
        else:
            coder = wrapped
    return {
        Role.RESEARCHER: [researcher],
        Role.CODER: [coder],
        Role.REVIEWER: reviewer,
        Role.QA: [qa],
    }
