import base64
import binascii
import re
from dataclasses import dataclass
from email.header import decode_header, make_header
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as URLRequest
from urllib.request import urlopen

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from httplib2.error import HttpLib2Error
from requests.exceptions import RequestException

MAX_EMAIL_BODY_CHARS = 12_000
GMAIL_REVOKE_URL = "https://oauth2.googleapis.com/revoke"


class GmailAPIError(RuntimeError):
    """Raised when the Gmail API request fails."""


class GmailAuthError(RuntimeError):
    """Raised when Gmail authorization has expired or cannot be refreshed."""


@dataclass(frozen=True)
class GmailEmail:
    sender: str
    subject: str
    date: str
    body: str


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._text: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._ignored_depth += 1
        elif tag in {"br", "p", "div", "li"} and not self._ignored_depth:
            self._text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag in {"p", "div", "li"} and not self._ignored_depth:
            self._text.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self._text.append(data)

    def get_text(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "".join(self._text)).strip()


def _decode_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except (LookupError, UnicodeDecodeError, ValueError):
        return value


def _decode_body(data: str) -> str:
    try:
        decoded = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
        return decoded.decode("utf-8", errors="replace")
    except (binascii.Error, ValueError):
        return ""


def _extract_body(payload: dict[str, Any]) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []

    def visit(part: dict[str, Any]) -> None:
        body = part.get("body") or {}
        headers = {
            header.get("name", "").lower(): header.get("value", "")
            for header in (part.get("headers") or [])
        }
        disposition = headers.get("content-disposition", "").lower()
        if (
            part.get("filename")
            or body.get("attachmentId")
            or disposition.startswith("attachment")
            or part.get("mimeType", "").lower() == "message/rfc822"
        ):
            return

        data = body.get("data")
        mime_type = part.get("mimeType", "").lower()
        if data and mime_type == "text/plain":
            plain_parts.append(_decode_body(data))
        elif data and mime_type == "text/html":
            html_parts.append(_decode_body(data))

        for child in part.get("parts") or []:
            visit(child)

    visit(payload)
    if plain_parts:
        return "\n".join(part for part in plain_parts if part).strip()
    if html_parts:
        parser = _HTMLTextParser()
        parser.feed("\n".join(html_parts))
        return parser.get_text()
    return ""


def revoke_google_token(token: str) -> None:
    """Revoke a Google OAuth token without logging its value."""
    if not token:
        return
    request = URLRequest(
        GMAIL_REVOKE_URL,
        data=urlencode({"token": token}).encode("ascii"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            if response.status >= 400:
                raise GmailAuthError("Google could not revoke the Gmail connection.")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise GmailAuthError("Google could not revoke the Gmail connection.") from exc


class GmailService:
    def __init__(self, credentials: Credentials, service: Any | None = None) -> None:
        self.credentials = credentials
        self.service = service

    def _get_service(self):
        if self.credentials.expired:
            if not self.credentials.refresh_token:
                raise GmailAuthError(
                    "Gmail authorization expired. Disconnect and connect again."
                )
            try:
                self.credentials.refresh(Request())
            except (GoogleAuthError, RequestException, OSError, ValueError) as exc:
                raise GmailAuthError(
                    "Gmail authorization expired. Disconnect and connect again."
                ) from exc

        if self.service is None:
            try:
                self.service = build(
                    "gmail",
                    "v1",
                    credentials=self.credentials,
                    cache_discovery=False,
                )
            except (
                GoogleAuthError,
                HttpError,
                HttpLib2Error,
                OSError,
                ValueError,
            ) as exc:
                raise GmailAPIError(
                    "Gmail API could not be initialized. Check your connection."
                ) from exc
        return self.service

    def fetch_latest(self, limit: int = 5) -> list[GmailEmail]:
        if limit < 0 or limit > 500:
            raise ValueError("Gmail fetch limit must be between 0 and 500.")
        if limit == 0:
            return []

        service = self._get_service()
        try:
            response = (
                service.users()
                .messages()
                .list(userId="me", q="in:inbox", maxResults=limit)
                .execute()
            )
        except HttpError as exc:
            if getattr(exc.resp, "status", None) == 401:
                raise GmailAuthError(
                    "Gmail authorization expired. Disconnect and connect again."
                ) from exc
            raise GmailAPIError(
                "Gmail could not fetch inbox messages. Check Gmail API access."
            ) from exc
        except (HttpLib2Error, OSError, TimeoutError) as exc:
            raise GmailAPIError("Gmail could not fetch inbox messages.") from exc

        messages = response.get("messages") or []
        emails: list[GmailEmail] = []
        for item in messages[:limit]:
            try:
                message = (
                    service.users()
                    .messages()
                    .get(userId="me", id=item["id"], format="full")
                    .execute()
                )
            except HttpError as exc:
                if getattr(exc.resp, "status", None) == 401:
                    raise GmailAuthError(
                        "Gmail authorization expired. Disconnect and connect again."
                    ) from exc
                raise GmailAPIError("Gmail could not fetch an inbox message.") from exc
            except (HttpLib2Error, OSError, TimeoutError) as exc:
                raise GmailAPIError("Gmail could not fetch an inbox message.") from exc

            headers = {
                header.get("name", "").lower(): header.get("value", "")
                for header in (message.get("payload", {}).get("headers") or [])
            }
            emails.append(
                GmailEmail(
                    sender=_decode_header(headers.get("from")),
                    subject=_decode_header(headers.get("subject")),
                    date=headers.get("date", ""),
                    body=_extract_body(message.get("payload") or {})[
                        :MAX_EMAIL_BODY_CHARS
                    ],
                )
            )
        return emails

    def disconnect(self) -> None:
        token = self.credentials.refresh_token or self.credentials.token or ""
        revoke_google_token(token)
