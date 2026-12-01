"""Tests for swarm.supervisor failure handling: retry, replace, escalate,
malformed handoffs, quorum, correction rounds, tie handling."""
import unittest

from swarm.agents import (
    AlwaysFailingAgent,
    DeterministicCoder,
    DeterministicQA,
    DeterministicResearcher,
    DeterministicReviewer,
    FlakyAgent,
    MalformedAgent,
    ModelBackedAgent,
    StageBreakingAgent,
)
from swarm.state import Outcome, Role, Stage, Verdict, evolve
from swarm.supervisor import Supervisor


def standard_agents(**overrides):
    agents = {
        Role.RESEARCHER: [DeterministicResearcher("r", ["note"])],
        Role.CODER: [DeterministicCoder("c", "def f(): pass",
                                        revised_code="def f(): return 1")],
        Role.REVIEWER: [DeterministicReviewer("rev", Verdict.APPROVE, "ok")],
        Role.QA: [DeterministicQA("qa", passed=True, note="pass")],
    }
    agents.update(overrides)
    return agents


class RoundAwareReviewer:
    """Requests changes in round 1, approves from round 2."""

    role = Role.REVIEWER

    def __init__(self, name):
        self.name = name

    def __call__(self, state):
        from swarm.state import Vote
        verdict = (Verdict.REQUEST_CHANGES if state.correction_round == 0
                   else Verdict.APPROVE)
        vote = Vote(self.name, verdict, "round-aware",
                    round=state.correction_round + 1)
        return evolve(state, review_votes=[*state.review_votes, vote])


class FailFirstQA:
    """QA that fails the first run, passes after a correction round."""

    role = Role.QA

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def __call__(self, state):
        self.calls += 1
        passed = self.calls > 1
        return evolve(state, qa_notes=[*state.qa_notes, "checked"],
                      qa_passed=passed)


class TestRetryAndReplace(unittest.TestCase):
    def test_flaky_agent_retried_then_succeeds(self):
        flaky = FlakyAgent(DeterministicResearcher("r", ["note"]),
                           fail_times=1)
        result = Supervisor(standard_agents(
            **{Role.RESEARCHER: [flaky]})).run("t", "retry-1")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.attempts["researcher"], 2)
        kinds = [e.kind for e in result.events]
        self.assertIn("retry", kinds)
        self.assertIn("handoff", kinds)

    def test_failing_agent_replaced_by_next_in_pool(self):
        agents = standard_agents(**{
            Role.CODER: [AlwaysFailingAgent(Role.CODER, "c-broken"),
                         DeterministicCoder("c-good", "def f(): pass")]})
        result = Supervisor(agents).run("t", "replace-1")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.code, "def f(): pass")
        self.assertIn("replace", [e.kind for e in result.events])

    def test_all_agents_fail_escalates_not_silently(self):
        agents = standard_agents(**{
            Role.CODER: [AlwaysFailingAgent(Role.CODER, "c-broken")]})
        result = Supervisor(agents).run("t", "escalate-1")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)
        self.assertEqual(result.state.stage, Stage.ESCALATED)
        self.assertTrue(result.state.errors)  # reason recorded
        self.assertIn("escalate", [e.kind for e in result.events])
        self.assertTrue(any("coder" in e for e in result.state.errors))

    def test_malformed_handoff_rejected_and_replaced(self):
        agents = standard_agents(**{
            Role.CODER: [MalformedAgent(Role.CODER, "c-broken"),
                         DeterministicCoder("c-good", "def f(): pass")]})
        result = Supervisor(agents).run("t", "malformed-1")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.code, "def f(): pass")
        self.assertTrue(any("malformed handoff rejected" in e
                            for e in result.state.errors))

    def test_stage_breaking_agent_rejected_and_replaced(self):
        agents = standard_agents(**{
            Role.RESEARCHER: [
                StageBreakingAgent(Role.RESEARCHER, "r-broken"),
                DeterministicResearcher("r-good", ["note"])]})
        result = Supervisor(agents).run("t", "stagebreak-1")
        self.assertTrue(result.ok)
        self.assertTrue(any("changed stage" in e
                            for e in result.state.errors))

    def test_flaky_beyond_attempts_escalates(self):
        flaky = FlakyAgent(DeterministicResearcher("r", ["note"]),
                           fail_times=5)
        result = Supervisor(standard_agents(
            **{Role.RESEARCHER: [flaky]}), max_attempts=2).run("t", "flaky-5")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)


class TestReviewAndVoting(unittest.TestCase):
    def test_failing_reviewer_skipped_quorum_met(self):
        agents = standard_agents(**{
            Role.REVIEWER: [
                AlwaysFailingAgent(Role.REVIEWER, "rev-broken"),
                DeterministicReviewer("rev-good", Verdict.APPROVE, "ok")]})
        result = Supervisor(agents).run("t", "quorum-1")
        self.assertTrue(result.ok)
        self.assertEqual(len(result.state.review_votes), 1)
        self.assertIn("skipped", [e.kind for e in result.events])

    def test_all_reviewers_fail_escalates(self):
        agents = standard_agents(**{
            Role.REVIEWER: [AlwaysFailingAgent(Role.REVIEWER, "rev-broken")]})
        result = Supervisor(agents).run("t", "quorum-0")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)

    def test_request_changes_loops_back_with_revised_code(self):
        agents = standard_agents(**{
            Role.REVIEWER: [RoundAwareReviewer("rev")]})
        result = Supervisor(agents).run("t", "correct-1")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.code, "def f(): return 1")
        self.assertEqual(result.state.correction_round, 1)
        self.assertEqual(len(result.state.review_votes), 2)
        self.assertEqual([v.round for v in result.state.review_votes],
                         [1, 2])
        self.assertIn("correction", [e.kind for e in result.events])

    def test_correction_rounds_exhausted_escalates(self):
        agents = standard_agents(**{
            Role.REVIEWER: [RoundAwareReviewer("rev")]})
        # RoundAwareReviewer approves in round 2, so cap rounds at 0:
        # even the first request-changes has nowhere to go.
        result = Supervisor(agents, max_correction_rounds=0).run(
            "t", "correct-0")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)

    def test_always_requesting_changes_escalates_after_max_rounds(self):
        reviewers = [DeterministicReviewer("rev", Verdict.REQUEST_CHANGES,
                                           "never good enough")]
        result = Supervisor(standard_agents(**{Role.REVIEWER: reviewers}),
                            max_correction_rounds=2).run("t", "correct-max")
        self.assertFalse(result.ok)
        self.assertEqual(result.state.correction_round, 2)

    def test_tie_without_breaker_escalates(self):
        agents = standard_agents(**{
            Role.REVIEWER: [
                DeterministicReviewer("rev1", Verdict.APPROVE, "fine"),
                DeterministicReviewer("rev2", Verdict.REQUEST_CHANGES,
                                      "no")]})
        result = Supervisor(agents, tie_breaker=None).run("t", "tie-1")
        self.assertFalse(result.ok)
        self.assertEqual(result.outcome, Outcome.ESCALATED)

    def test_tie_with_breaker_requests_changes_then_approves(self):
        agents = standard_agents(**{
            Role.REVIEWER: [
                DeterministicReviewer("rev1", Verdict.APPROVE, "fine"),
                RoundAwareReviewer("rev2")]})
        result = Supervisor(agents).run("t", "tie-2")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.correction_round, 1)


class TestQAAndModelAgents(unittest.TestCase):
    def test_qa_failure_loops_back_then_passes(self):
        qa = FailFirstQA("qa")
        result = Supervisor(standard_agents(**{Role.QA: [qa]})).run(
            "t", "qa-fail")
        self.assertTrue(result.ok)
        self.assertEqual(qa.calls, 2)
        self.assertEqual(result.state.correction_round, 1)

    def test_model_backed_agent_with_fake_call(self):
        def fake_call(prompt, state):
            self.assertIn("write f()", prompt)
            return "note: use trial division"

        def apply(reply, state):
            return evolve(state, research_notes=[*state.research_notes,
                                                 reply])

        agents = standard_agents(**{
            Role.RESEARCHER: [ModelBackedAgent(
                Role.RESEARCHER, "researcher-model", fake_call, apply)]})
        result = Supervisor(agents).run("write f()", "model-1")
        self.assertTrue(result.ok)
        self.assertIn("note: use trial division",
                      result.state.research_notes)


if __name__ == "__main__":
    unittest.main()
