"""LLM Client for Google Gemini API with retry logic."""

import time

from google import genai
from google.genai.errors import APIError
from google.genai.types import GenerateContentConfig
from pydantic import BaseModel, ValidationError

from config import DEFAULT_MODEL, GEMINI_API_KEY, MAX_RETRIES, RETRY_DELAY
from utils import get_logger

logger = get_logger(__name__)


class LLMServiceError(RuntimeError):
    """Raised when the Gemini service cannot produce a response."""


class LLMClient:
    """Gemini API client"""

    def __init__(
        self, model_name=DEFAULT_MODEL, max_retries=MAX_RETRIES, retry_delay=RETRY_DELAY
    ):
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def call(self, prompt: str, **kwargs) -> str:
        """Send prompt to Gemini API"""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    contents=prompt, model=self.model_name, **kwargs
                )
                if response and response.text:
                    return response.text.strip()
                else:
                    raise LLMServiceError("Empty response received")

            except (APIError, TimeoutError, OSError, RuntimeError, ValueError) as e:
                if attempt == self.max_retries:
                    raise LLMServiceError(
                        f"API call failed after {self.max_retries + 1} attempts: {e}"
                    ) from e

                time.sleep(self.retry_delay * (2**attempt))

        raise RuntimeError("LLM call failed before producing a response")

    def call_structured(self, prompt: str, output_schema: type[BaseModel]) -> BaseModel:
        """Request and validate structured JSON, retrying once if its shape is invalid."""
        config = GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=output_schema,
        )

        for attempt in range(2):
            response_text = self.call(prompt, config=config)
            try:
                return output_schema.model_validate_json(response_text)
            except ValidationError:
                if attempt == 1:
                    return output_schema(
                        label="Uncertain",
                        reasoning="The model returned an invalid response twice.",
                        intent="Could not determine",
                        risk_factors=["invalid_model_output"],
                    )

                prompt = (
                    f"{prompt}\n\n"
                    "Return only valid JSON matching the required response schema."
                )

        raise RuntimeError("Structured LLM call ended without a result")
