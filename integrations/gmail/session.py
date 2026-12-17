from collections.abc import MutableMapping
from typing import Any

from .service import GmailService


def disconnect_gmail(session_state: MutableMapping[str, Any]) -> None:
    """Clear session-held Gmail state and revoke the user's Google token."""
    credentials = session_state.pop("gmail_credentials", None)
    session_state.pop("gmail_results", None)
    if credentials is not None:
        GmailService(credentials).disconnect()
