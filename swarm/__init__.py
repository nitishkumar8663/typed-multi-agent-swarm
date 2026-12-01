"""Typed multi-agent swarm - researcher/coder/reviewer topology with typed
state passing, consensus voting, and supervisor orchestration.

Stdlib-only Python, no services, no models. Deterministic stub agents make
every run testable; real local-model agents plug in behind the same
contract (see :mod:`swarm.agents.ModelBackedAgent` and
:mod:`swarm.ollama`).
"""

from .agents import (
    Agent,
    AlwaysFailingAgent,
    DeterministicCoder,
    DeterministicDesigner,
    DeterministicQA,
    DeterministicResearcher,
    DeterministicReviewer,
    FlakyAgent,
    MalformedAgent,
    ModelBackedAgent,
    StageBreakingAgent,
)
from .errors import (
    AgentFailedError,
    NoAgentAvailableError,
    OllamaError,
    QuorumError,
    StateValidationError,
    SwarmError,
)
from .ollama import DEFAULT_ENDPOINT, ollama_generate
from .state import (
    ROLE_MODELS,
    Handoff,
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
from .supervisor import (
    DEFAULT_TOPOLOGY,
    RunEvent,
    RunResult,
    STAGE_ROLE,
    Supervisor,
)
from .voting import Tally, tally_votes

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentFailedError",
    "AlwaysFailingAgent",
    "DEFAULT_ENDPOINT",
    "DEFAULT_TOPOLOGY",
    "DeterministicCoder",
    "DeterministicDesigner",
    "DeterministicQA",
    "DeterministicResearcher",
    "DeterministicReviewer",
    "FlakyAgent",
    "Handoff",
    "MalformedAgent",
    "ModelBackedAgent",
    "NoAgentAvailableError",
    "OllamaError",
    "Outcome",
    "QuorumError",
    "ROLE_MODELS",
    "Role",
    "RunEvent",
    "RunResult",
    "STAGE_ROLE",
    "Stage",
    "StageBreakingAgent",
    "StateValidationError",
    "Supervisor",
    "SwarmError",
    "SwarmState",
    "Tally",
    "Verdict",
    "Vote",
    "evolve",
    "new_task",
    "ollama_generate",
    "state_from_dict",
    "state_to_dict",
    "tally_votes",
    "validate_state",
]
