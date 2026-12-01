"""Errors for the typed multi-agent swarm library."""


class SwarmError(Exception):
    """Base error for the swarm library."""


class StateValidationError(SwarmError):
    """A state (or a dict claiming to be one) failed schema validation.

    Raised by ``validate_state`` / ``state_from_dict`` / ``evolve`` and by
    the supervisor when an agent hands back a state that does not match
    the schema. The message names the offending field.
    """


class AgentFailedError(SwarmError):
    """An agent failed to do its step (raised by the agent itself)."""


class NoAgentAvailableError(SwarmError):
    """No agent is registered for a role the topology needs."""


class QuorumError(SwarmError):
    """Too few review votes were collected to decide (e.g. all reviewers
    failed, or the pool produced no usable votes)."""


class OllamaError(SwarmError):
    """The local Ollama endpoint could not be reached or errored."""
