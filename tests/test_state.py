"""Tests for swarm.state: schema validation, stage gates, serialisation."""
import unittest

from swarm.errors import StateValidationError
from swarm.state import (
    Outcome,
    Role,
    Stage,
    SwarmState,
    Verdict,
    Vote,
    evolve,
    new_task,
    state_from_dict,
    state_to_dict,
    validate_state,
)


def _bad_code_state():
    """A state whose `code` field breaks the schema (int, not str)."""
    state = evolve(new_task("t", "t1"), research_notes=["n"],
                   code="x = 1")
    object.__setattr__(state, "code", 123)
    return state


class TestValidStates(unittest.TestCase):
    def test_new_task_is_valid(self):
        state = new_task("write f()", "t1")
        self.assertEqual(state.stage, Stage.RESEARCH)
        self.assertEqual(state.task_id, "t1")
        validate_state(state)

    def test_empty_task_rejected(self):
        with self.assertRaises(StateValidationError):
            new_task("   ", "t1")

    def test_evolve_applies_and_validates(self):
        state = evolve(new_task("t", "t1"), research_notes=["a", "b"])
        self.assertEqual(state.research_notes, ["a", "b"])
        self.assertEqual(state.stage, Stage.RESEARCH)

    def test_evolve_unknown_field_rejected(self):
        with self.assertRaises(StateValidationError):
            evolve(new_task("t", "t1"), nope="x")

    def test_evolve_does_not_mutate_input(self):
        before = new_task("t", "t1")
        after = evolve(before, research_notes=["a"])
        self.assertEqual(before.research_notes, [])
        self.assertEqual(after.research_notes, ["a"])


class TestTypeValidation(unittest.TestCase):
    def test_wrong_typed_code_rejected(self):
        with self.assertRaises(StateValidationError):
            validate_state(_bad_code_state())

    def test_non_string_in_research_notes_rejected(self):
        state = new_task("t", "t1")
        object.__setattr__(state, "research_notes", ["ok", 5])
        with self.assertRaises(StateValidationError):
            validate_state(state)

    def test_bool_is_not_an_int(self):
        state = new_task("t", "t1")
        object.__setattr__(state, "correction_round", True)
        with self.assertRaises(StateValidationError):
            validate_state(state)

    def test_negative_correction_round_rejected(self):
        with self.assertRaises(StateValidationError):
            evolve(new_task("t", "t1"), correction_round=-1)

    def test_negative_attempt_count_rejected(self):
        with self.assertRaises(StateValidationError):
            evolve(new_task("t", "t1"), attempts={"coder": -1})

    def test_wrong_typed_stage_rejected(self):
        state = new_task("t", "t1")
        object.__setattr__(state, "stage", "review")
        with self.assertRaises(StateValidationError):
            validate_state(state)

    def test_not_a_state_rejected(self):
        with self.assertRaises(StateValidationError):
            validate_state({"task_id": "t1"})

    def test_escalate_vote_rejected(self):
        # ESCALATE is a supervisor outcome, never a reviewer vote.
        state = new_task("t", "t1")
        object.__setattr__(state, "review_votes",
                           [Vote("r1", Verdict.ESCALATE, "x")])
        with self.assertRaises(StateValidationError):
            validate_state(state)

    def test_vote_round_zero_rejected(self):
        state = new_task("t", "t1")
        object.__setattr__(state, "review_votes",
                           [Vote("r1", Verdict.APPROVE, "x", round=0)])
        with self.assertRaises(StateValidationError):
            validate_state(state)


class TestStageGates(unittest.TestCase):
    def _review_ready(self):
        return evolve(new_task("t", "t1"), research_notes=["n"],
                      code="def f(): pass")

    def test_review_without_code_rejected(self):
        # evolve itself raises: validation runs on construction.
        with self.assertRaises(StateValidationError):
            evolve(new_task("t", "t1"), research_notes=["n"],
                   stage=Stage.REVIEW)

    def test_review_without_research_rejected(self):
        with self.assertRaises(StateValidationError):
            evolve(new_task("t", "t1"), code="def f(): pass",
                   stage=Stage.REVIEW)

    def test_done_requires_approve_and_approved(self):
        state = self._review_ready()
        with self.assertRaises(StateValidationError):
            # DONE with no verdict at all.
            evolve(state, stage=Stage.DONE, outcome=Outcome.APPROVED)
        with self.assertRaises(StateValidationError):
            evolve(state, stage=Stage.DONE, verdict=Verdict.REQUEST_CHANGES,
                   outcome=Outcome.APPROVED)
        ok = evolve(state, stage=Stage.DONE, verdict=Verdict.APPROVE,
                    outcome=Outcome.APPROVED)
        self.assertEqual(ok.stage, Stage.DONE)

    def test_escalated_requires_outcome_and_error(self):
        state = self._review_ready()
        with self.assertRaises(StateValidationError):
            evolve(state, stage=Stage.ESCALATED,
                   outcome=Outcome.ESCALATED, errors=[])
        ok = evolve(state, stage=Stage.ESCALATED,
                    outcome=Outcome.ESCALATED, errors=["boom"])
        self.assertEqual(ok.stage, Stage.ESCALATED)

    def test_qa_notes_without_verdict_rejected(self):
        with self.assertRaises(StateValidationError):
            evolve(self._review_ready(), stage=Stage.QA,
                   qa_notes=["checked"], qa_passed=None)


class TestSerialisation(unittest.TestCase):
    def test_round_trip(self):
        state = evolve(new_task("t", "t1"), research_notes=["n"],
                       code="def f(): pass", stage=Stage.REVIEW,
                       review_votes=[Vote("r1", Verdict.APPROVE, "ok")],
                       attempts={"researcher": 1})
        restored = state_from_dict(state_to_dict(state))
        self.assertEqual(restored, state)

    def test_missing_required_field_rejected(self):
        with self.assertRaises(StateValidationError):
            state_from_dict({"task": "t"})

    def test_unknown_field_rejected(self):
        with self.assertRaises(StateValidationError):
            state_from_dict({"task_id": "t1", "task": "t", "surprise": 1})

    def test_wrong_typed_field_rejected(self):
        with self.assertRaises(StateValidationError):
            state_from_dict({"task_id": "t1", "task": "t", "code": 123})

    def test_unknown_stage_value_rejected(self):
        with self.assertRaises(StateValidationError):
            state_from_dict({"task_id": "t1", "task": "t",
                             "stage": "bogus"})

    def test_not_a_dict_rejected(self):
        with self.assertRaises(StateValidationError):
            state_from_dict(["t1", "t"])

    def test_unknown_role_in_handoff_rejected(self):
        data = {"task_id": "t1", "task": "t",
                "handoffs": [{"from_role": "wizard", "to_role": "coder",
                              "stage": "code", "seq": 1}]}
        with self.assertRaises(StateValidationError):
            state_from_dict(data)


if __name__ == "__main__":
    unittest.main()
