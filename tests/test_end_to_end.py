"""End-to-end tests: a full supervised run with stub agents, audit trail,
and serialisation of the final state."""
import unittest

from swarm.agents import (
    DeterministicCoder,
    DeterministicQA,
    DeterministicResearcher,
    DeterministicReviewer,
)
from swarm.state import (
    Outcome,
    Role,
    Stage,
    Verdict,
    state_from_dict,
    state_to_dict,
    validate_state,
)
from swarm.supervisor import Supervisor


def full_agents():
    return {
        Role.RESEARCHER: [DeterministicResearcher(
            "researcher-qwen3.8",
            ["trial division up to sqrt(n)", "n < 2 is not prime"])],
        Role.CODER: [DeterministicCoder(
            "coder-qwen3-coder",
            "def is_prime(n):\n    return n >= 2")],
        Role.REVIEWER: [
            DeterministicReviewer("reviewer-glimmer-1", Verdict.APPROVE,
                                  "correct"),
            DeterministicReviewer("reviewer-glimmer-2", Verdict.APPROVE,
                                  "no scope creep"),
        ],
        Role.QA: [DeterministicQA("qa-qwen3.8", passed=True,
                                  note="is_prime(2)=True, is_prime(4)=False")],
    }


class TestEndToEnd(unittest.TestCase):
    def test_full_run_approved(self):
        result = Supervisor(full_agents()).run(
            "Write is_prime(n)", "e2e-1")
        self.assertTrue(result.ok)
        self.assertEqual(result.outcome, Outcome.APPROVED)
        state = result.state
        self.assertEqual(state.stage, Stage.DONE)
        self.assertEqual(state.verdict, Verdict.APPROVE)
        self.assertEqual(state.outcome, Outcome.APPROVED)
        self.assertEqual(len(state.research_notes), 2)
        self.assertIn("is_prime", state.code)
        self.assertEqual(len(state.review_votes), 2)
        self.assertTrue(state.qa_passed)

    def test_final_state_validates_and_round_trips(self):
        result = Supervisor(full_agents()).run("Write is_prime(n)", "e2e-2")
        validate_state(result.state, where="e2e final state")
        restored = state_from_dict(state_to_dict(result.state))
        self.assertEqual(restored, result.state)

    def test_audit_trail_covers_the_run(self):
        result = Supervisor(full_agents()).run("Write is_prime(n)", "e2e-3")
        kinds = [e.kind for e in result.events]
        self.assertEqual(kinds[0], "run_started")
        self.assertEqual(kinds[-1], "run_finished")
        for expected in ("handoff", "vote", "tally"):
            self.assertIn(expected, kinds)
        seqs = [e.seq for e in result.events]
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))

    def test_attempts_recorded_per_role(self):
        result = Supervisor(full_agents()).run("Write is_prime(n)", "e2e-4")
        self.assertEqual(result.state.attempts, {
            "researcher": 1, "coder": 1, "reviewer": 2, "qa": 1})

    def test_votes_carry_voter_verdict_and_round(self):
        result = Supervisor(full_agents()).run("Write is_prime(n)", "e2e-5")
        voters = {v.voter for v in result.state.review_votes}
        self.assertEqual(voters, {"reviewer-glimmer-1",
                                  "reviewer-glimmer-2"})
        self.assertTrue(all(v.verdict is Verdict.APPROVE
                            for v in result.state.review_votes))
        self.assertTrue(all(v.round == 1
                            for v in result.state.review_votes))

    def test_escalated_run_is_auditable_too(self):
        agents = full_agents()
        agents[Role.CODER] = []
        with self.assertRaises(ValueError):
            Supervisor(agents)  # no coder at all: fail fast
        from swarm.agents import AlwaysFailingAgent
        agents[Role.CODER] = [AlwaysFailingAgent(Role.CODER, "c-broken")]
        result = Supervisor(agents).run("Write is_prime(n)", "e2e-6")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)
        validate_state(result.state, where="escalated final state")
        self.assertIn("escalate", [e.kind for e in result.events])


if __name__ == "__main__":
    unittest.main()
