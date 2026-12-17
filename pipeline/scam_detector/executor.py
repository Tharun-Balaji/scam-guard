from llm.client import LLMClient, LLMServiceError
from llm.gmail_output import GmailDetectionOutput
from utils import get_logger

logger = get_logger(__name__)


class LLMExecutor:
    """Executes prompts using the LLM client."""

    def __init__(self, model: str | None = None) -> None:
        """
        Initialize the LLM executor.

        Args:
            model: Optional specific model to use. If None, uses default from config.
        """
        self.llm: LLMClient = LLMClient(model) if model else LLMClient()
        logger.info("Initialized LLMExecutor")

    def execute(self, prompt: str) -> str:
        """
        Execute the prompt using the LLM and return the raw response.

        Args:
            prompt: The formatted prompt string to send to the LLM

        Returns:
            Raw text response from the LLM

        Raises:
            Exception: If LLM call fails after all retries
        """
        logger.info(f"Executing LLM with prompt length: {len(prompt)}")
        try:
            response = self.llm.call(prompt)
            logger.info(f"LLM execution successful, response length: {len(response)}")
            return response
        except LLMServiceError as e:
            logger.error(f"LLM execution failed: {e!s}")
            raise

    def execute_structured(self, prompt: str) -> dict[str, object]:
        """Execute the Gmail prompt using its validated response schema."""
        logger.info("Executing structured Gmail classification")
        try:
            result = self.llm.call_structured(prompt, GmailDetectionOutput)
            return result.model_dump()
        except LLMServiceError as exc:
            logger.error("Structured Gmail classification failed")
            raise LLMServiceError("Gmail message analysis failed") from exc
