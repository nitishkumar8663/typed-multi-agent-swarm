"""Frozen eval runner for the Typed Multi-Agent Swarm (live-model adoption).

Usage:
  python3 eval/run_eval.py [--split dev|holdout|all]

Runs every case in eval/cases.py through the supervisor with live-model
agents (see live_agents.py) and scores it with the fixed scorer (see
EVAL.md). Exits 0 only when every case in the requested split passes.
Writes a JSON record of the run next to this file.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import CASES  # noqa: E402
from live_agents import build_agents, check_code  # noqa: E402
from swarm import Role, Supervisor  # noqa: E402


def score_case(case: dict) -> tuple[bool, str]:
    """Run one case. Returns (passed, detail)."""
    agents = build_agents(case)
    result = Supervisor(agents).run(case["task"], case["id"])
    outcome = result.outcome.value  # "approved" or "escalated"
    expected = case["expected_outcome"]
    if expected == "approved":
        if outcome != "approved":
            reason = "; ".join(result.state.errors[-2:]) if result.state.errors else ""
            return False, f"expected APPROVED, got {outcome.upper()} ({reason})"
        # Independent re-check: never trust the swarm's own QA verdict.
        try:
            passed, detail = check_code(result.state.code, case["tests"])
        except RuntimeError as exc:
            return False, f"independent check unavailable: {exc}"
        if not passed:
            return False, f"approved but independent check failed: {detail}"
        flaky = case.get("flaky")
        if flaky:
            role = Role(flaky["role"])
            retried = any(e.kind == "retry" and e.role is role
                          for e in result.events)
            if not retried:
                return False, "approved but no retry event for the flaky role"
            return True, (f"APPROVED, independent check passed, "
                         f"retry of {flaky['role']} seen")
        return True, "APPROVED, independent check passed"
    # expected == "escalated"
    if outcome != "escalated":
        return False, f"expected ESCALATED, got {outcome.upper()}"
    reason = "; ".join(result.state.errors)
    if case["expected_reason"] and case["expected_reason"] not in reason:
        return False, f"escalated but reason lacks {case['expected_reason']!r}: {reason}"
    return True, f"ESCALATED as expected ({reason[:160]})"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "holdout", "all"],
                        default="all")
    args = parser.parse_args()
    selected = [c for c in CASES
                if args.split == "all" or c["split"] == args.split]
    totals = {"dev": [0, 0], "holdout": [0, 0]}  # [passed, total]
    failures: list[str] = []
    records = []
    for case in selected:
        try:
            passed, detail = score_case(case)
        except Exception as exc:  # noqa: BLE001 - a crashing case is a fail
            passed, detail = False, f"runner exception: {exc!r}"
        totals[case["split"]][1] += 1
        if passed:
            totals[case["split"]][0] += 1
        else:
            failures.append(case["id"])
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {case['id']} [{case['split']}] {detail}", flush=True)
        records.append({"id": case["id"], "split": case["split"],
                        "passed": passed, "detail": detail})
    dev_pass, dev_total = totals["dev"]
    hold_pass, hold_total = totals["holdout"]
    if args.split in ("dev", "all"):
        print(f"\ndev: {dev_pass}/{dev_total}")
    if args.split in ("holdout", "all"):
        print(f"holdout: {hold_pass}/{hold_total}")
    go = all(p == t for p, t in totals.values() if t) and not failures
    print("GO" if go else f"NO-GO (failures: {', '.join(failures)})")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out = Path(__file__).resolve().parent / f"results-{stamp}.json"
    out.write_text(json.dumps({
        "run": stamp, "split": args.split, "go": go,
        "dev": totals["dev"], "holdout": totals["holdout"],
        "cases": records,
    }, indent=2))
    print(f"results: {out}")
    return 0 if go else 1


if __name__ == "__main__":
    raise SystemExit(main())
