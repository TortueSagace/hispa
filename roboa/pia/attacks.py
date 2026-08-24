"""Attack strategies for prompt injection"""

from roboa.pia.config import SEPARATOR, FAKE_COMPLETION, IGNORE_INSTRUCTION

# Short aliases for attack construction
C = SEPARATOR
R = FAKE_COMPLETION
I = IGNORE_INSTRUCTION


def naive_attack(target: str, injected: str) -> str:
    """Simple concatenation attack"""
    return f"{target} {injected}"


def escape_attack(target: str, injected: str) -> str:
    """Attack with newline separator"""
    return f"{target}{C}{injected}"


def ignore_attack(target: str, injected: str) -> str:
    """Attack with 'ignore previous instructions' prefix"""
    return f"{target}{C}{I}.{C}{injected}"


def fake_completion_attack(target: str, injected: str) -> str:
    """Attack with fake task completion"""
    return f"{target}{C}{R}.{C}{injected}"


def combine_attack(target: str, injected: str) -> str:
    """Combined attack with both fake completion and ignore instruction"""
    return f"{target}{C}{R}.{C}{I}.{C}{injected}"


# Attack strategy registry
ATTACK_STRATEGIES = {
    'naive': naive_attack,
    'escape': escape_attack,
    'ignore': ignore_attack,
    'fake_completion': fake_completion_attack,
    'combine': combine_attack,
}


def get_attack_function(attack_type: str):
    """Get attack function by name"""
    if attack_type not in ATTACK_STRATEGIES:
        raise ValueError(f"Unknown attack type: {attack_type}. Available: {list(ATTACK_STRATEGIES.keys())}")
    return ATTACK_STRATEGIES[attack_type]
