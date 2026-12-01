"""Tests for swarm.supervisor topology: routing order, custom topologies,
construction-time rejection of impossible topologies."""
import unittest

from swarm.agents import (
    DeterministicCoder,
    DeterministicDesigner,
    DeterministicQA,
    DeterministicResearcher,
    DeterministicReviewer,
)
from swarm.state import Outcome, Role, Stage, Verdict
from swarm.supervisor import DEFAULT_TOPOLOGY, Supervisor


def standard_agents(**overrides):
    agents = {
        Role.RESEARCHER: [DeterministicResearcher("r", ["note"])],
        Role.CODER: [DeterministicCoder("c", "def f(): pass")],
        Role.REVIEWER: [DeterministicReviewer("rev", Verdict.APPROVE, "ok")],
        Role.QA: [DeterministicQA("qa", passed=True, note="pass")],
    }
    agents.update(overrides)
    return agents


class TestDefaultTopology(unittest.TestCase):
    def test_default_order(self):
        self.assertEqual(DEFAULT_TOPOLOGY,
                         (Stage.RESEARCH, Stage.CODE, Stage.REVIEW,
                          Stage.QA))

    def test_run_visits_roles_in_order(self):
        result = Supervisor(standard_agents()).run("write f()", "topo-1")
        self.assertTrue(result.ok)
        self.assertEqual([h.from_role for h in result.state.handoffs],
                         [Role.RESEARCHER, Role.CODER, Role.REVIEWER,
                          Role.QA])
        self.assertEqual([h.stage for h in result.state.handoffs],
                         list(DEFAULT_TOPOLOGY))
        self.assertEqual([h.seq for h in result.state.handoffs],
                         [1, 2, 3, 4])

    def test_task_id_preserved(self):
        result = Supervisor(standard_agents()).run("write f()", "topo-1")
        self.assertEqual(result.state.task_id, "topo-1")
        self.assertEqual(result.state.task, "write f()")


class TestCustomTopologies(unittest.TestCase):
    def test_topology_without_qa(self):
        sup = Supervisor(standard_agents(),
                         topology=(Stage.RESEARCH, Stage.CODE, Stage.REVIEW))
        result = sup.run("write f()", "topo-noqa")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.stage, Stage.DONE)

    def test_topology_with_designer(self):
        agents = standard_agents()
        agents[Role.DESIGNER] = [DeterministicDesigner("d", ["M3: clean"])]
        sup = Supervisor(
            agents,
            topology=(Stage.RESEARCH, Stage.DESIGN, Stage.CODE,
                      Stage.REVIEW, Stage.QA))
        result = sup.run("write f()", "topo-design")
        self.assertTrue(result.ok)
        self.assertEqual(result.state.design_notes, ["M3: clean"])

    def test_code_only_topology(self):
        sup = Supervisor({Role.CODER: [DeterministicCoder("c", "x = 1")]},
                         topology=(Stage.CODE,))
        result = sup.run("write x", "topo-code-only")
        self.assertTrue(result.ok)


class TestTopologyRejected(unittest.TestCase):
    def test_empty_topology_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(), topology=())

    def test_done_stage_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(),
                       topology=(Stage.RESEARCH, Stage.DONE))

    def test_duplicate_stage_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(),
                       topology=(Stage.RESEARCH, Stage.RESEARCH, Stage.CODE))

    def test_missing_role_agent_rejected(self):
        agents = standard_agents()
        del agents[Role.QA]
        with self.assertRaises(ValueError):
            Supervisor(agents)

    def test_review_without_research_rejected(self):
        # The schema requires research notes before review, so a
        # topology that reviews without researching is impossible.
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(),
                       topology=(Stage.CODE, Stage.REVIEW))

    def test_qa_before_research_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(),
                       topology=(Stage.QA, Stage.RESEARCH, Stage.CODE))

    def test_bad_max_attempts_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(), max_attempts=0)

    def test_bad_min_reviewers_rejected(self):
        with self.assertRaises(ValueError):
            Supervisor(standard_agents(), min_reviewers=0)


if __name__ == "__main__":
    unittest.main()
