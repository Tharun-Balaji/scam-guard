from typing import Literal

from pydantic import BaseModel


class GmailDetectionOutput(BaseModel):
    label: Literal["Scam", "Not Scam", "Uncertain"]
    reasoning: str
    intent: str
    risk_factors: list[str]
