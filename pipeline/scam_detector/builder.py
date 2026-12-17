"""Prompt building functions for scam detection."""

from llm.prompts import generate_prompt


def build_prompt(message: str, strategy: str = "react", source: str = "default") -> str:
    """
    Build a prompt for the given message based on strategy.

    Args:
        message: The input message to create a prompt for
        strategy: The prompting strategy to use

    Returns:
        A formatted prompt string ready for LLM execution
    """
    if strategy == "react" and source in {"default", "gmail"}:
        return generate_prompt(message, source=source)
    else:
        if source not in {"default", "gmail"}:
            raise ValueError(f"Unsupported prompt source: {source}")
        raise NotImplementedError(f"Strategy '{strategy}' is not supported yet.")
