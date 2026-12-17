import base64
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from google_auth_oauthlib.flow import Flow
from oauthlib.oauth2.rfc6749.errors import OAuth2Error

from config import GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REDIRECT_URI

GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
OAUTH_STATE_TTL_SECONDS = 600


class GmailOAuthError(RuntimeError):
    """Raised when Gmail OAuth cannot be completed safely."""


@dataclass(frozen=True)
class GmailOAuthSettings:
    client_id: str
    client_secret: str
    redirect_uri: str | None = None

    @classmethod
    def from_config(cls) -> "GmailOAuthSettings":
        if not GMAIL_CLIENT_ID or not GMAIL_CLIENT_SECRET:
            raise GmailOAuthError(
                "Gmail OAuth is not configured. Set GMAIL_CLIENT_ID and "
                "GMAIL_CLIENT_SECRET in Streamlit secrets or .env."
            )
        return cls(
            client_id=GMAIL_CLIENT_ID,
            client_secret=GMAIL_CLIENT_SECRET,
            redirect_uri=GMAIL_REDIRECT_URI,
        )

    def client_config(self, redirect_uri: str) -> dict[str, object]:
        return {
            "web": {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": [redirect_uri],
            }
        }


def resolve_redirect_uri(app_url: str | None, configured_uri: str | None = None) -> str:
    """Choose a configured callback URL or derive one from the current app URL."""
    candidate = configured_uri or app_url or "http://localhost:8501"
    parts = urlsplit(candidate)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.fragment
        or parts.scheme not in {"http", "https"}
    ):
        raise GmailOAuthError("The Gmail OAuth redirect URI is invalid.")

    is_local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
    if parts.scheme != "https" and not is_local:
        raise GmailOAuthError("Hosted Gmail OAuth redirect URIs must use HTTPS.")

    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))


def _encode_state(payload: str) -> str:
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii").rstrip("=")


def _decode_state(state: str) -> str:
    padding = "=" * (-len(state) % 4)
    return base64.urlsafe_b64decode(state + padding).decode("utf-8")


def create_oauth_state(client_secret: str, now: int | None = None) -> str:
    issued_at = int(time.time()) if now is None else now
    nonce = secrets.token_urlsafe(24)
    unsigned = f"{issued_at}.{nonce}"
    signature = hmac.new(
        client_secret.encode("utf-8"), unsigned.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return _encode_state(f"{unsigned}.{signature}")


def validate_oauth_state(
    state: str,
    client_secret: str,
    now: int | None = None,
) -> None:
    try:
        issued_at_text, nonce, signature = _decode_state(state).split(".", 2)
        issued_at = int(issued_at_text)
    except (ValueError, UnicodeDecodeError):
        raise GmailOAuthError("The Gmail OAuth state is invalid.") from None

    unsigned = f"{issued_at}.{nonce}"
    expected_signature = hmac.new(
        client_secret.encode("utf-8"), unsigned.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    current_time = int(time.time()) if now is None else now
    if not hmac.compare_digest(signature, expected_signature):
        raise GmailOAuthError("The Gmail OAuth state is invalid.")
    if issued_at > current_time or current_time - issued_at > OAUTH_STATE_TTL_SECONDS:
        raise GmailOAuthError("The Gmail OAuth state has expired. Please reconnect.")


def create_authorization_url(settings: GmailOAuthSettings, redirect_uri: str) -> str:
    state = create_oauth_state(settings.client_secret)
    flow = Flow.from_client_config(
        settings.client_config(redirect_uri),
        scopes=[GMAIL_READONLY_SCOPE],
        state=state,
    )
    flow.redirect_uri = redirect_uri
    authorization_url, _ = flow.authorization_url(
        access_type="offline",
        prompt="consent",
    )
    return authorization_url


def exchange_authorization_code(
    settings: GmailOAuthSettings,
    redirect_uri: str,
    code: str,
    state: str,
    *,
    now: int | None = None,
):
    validate_oauth_state(state, settings.client_secret, now=now)
    flow = Flow.from_client_config(
        settings.client_config(redirect_uri),
        scopes=[GMAIL_READONLY_SCOPE],
        state=state,
    )
    flow.redirect_uri = redirect_uri
    try:
        flow.fetch_token(code=code)
    except (OAuth2Error, OSError, ValueError) as exc:
        raise GmailOAuthError(
            "Google sign-in failed. Please try connecting Gmail again."
        ) from exc

    credentials = flow.credentials
    if not credentials.has_scopes([GMAIL_READONLY_SCOPE]):
        raise GmailOAuthError(
            "Google did not grant Gmail read-only access. Please reconnect."
        )
    return credentials
