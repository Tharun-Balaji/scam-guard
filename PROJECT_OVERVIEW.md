# Scam Guard Project Overview

## Purpose

Scam Guard is a Python application that uses Google's Gemini LLM to classify text
messages as:

- `Scam`
- `Not Scam`
- `Uncertain`

For each message, the application is intended to explain the classification,
identify the suspected intent, and list risk factors such as urgency,
financial requests, impersonation, suspicious links, or emotional manipulation.

The project provides:

- A Streamlit web interface for single-message checks and CSV dataset evaluation
- A command-line interface for checking one message
- A command-line evaluation script for measuring model performance
- A Gmail tab for read-only phishing checks on five recent inbox messages

## Project Structure

```text
scam-guard/
├── main.py                     # Interactive command-line entry point
├── evaluate.py                 # CSV evaluation and accuracy metrics
├── config.py                   # Environment settings, model settings, and paths
├── utils.py                    # Logging, JSON extraction, and file helpers
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Formatting and linting dependencies
├── pyproject.toml              # Black and isort configuration
├── dataset.csv                 # Main CSV dataset
├── test_scam_dataset.csv       # Small test/evaluation CSV
├── llm/
│   ├── client.py               # Gemini API client and retry logic
│   ├── gmail_output.py         # Strict Gmail response schema
│   ├── parser.py               # Pydantic output schema and validation
│   ├── prompts.py              # Prompt template loader and formatter
│   └── prompts/
│       ├── react.md            # Existing ReAct scam-analysis prompt
│       └── gmail.md            # Gmail phishing-analysis prompt
├── integrations/
│   └── gmail/
│       ├── oauth.py            # Gmail read-only OAuth and state validation
│       ├── service.py          # Inbox fetch, body extraction, and revocation
│       └── session.py          # Session-local token revocation and cleanup
├── pipeline/
│   └── scam_detector/
│       ├── detector.py         # Coordinates prompt, API call, and parsing
│       ├── builder.py          # Selects and builds the prompt
│       ├── executor.py         # Calls the LLM through the client
│       └── parser.py           # Converts raw model text into a dictionary
├── streamlit/
│   └── app.py                  # Web UI and dataset evaluation interface
└── gmail_eval.csv              # Synthetic Gmail evaluation messages
```

The `.streamlit/` directory contains the Streamlit light-theme configuration,
and `.example.env` shows the environment variable names used by the project.

## Detection Flow

1. A message is entered through the CLI or Streamlit interface.
2. `ScamDetector` sends the message to the prompt builder.
3. The ReAct prompt asks the model to analyze the message and return JSON.
4. `LLMExecutor` sends the prompt to Google Gemini with retry logic.
5. `OutputParser` extracts JSON from the model response.
6. The UI or evaluator displays or uses the `label`, `reasoning`, `intent`, and
   `risk_factors` fields.

For Gmail analysis, the app includes the sender, subject, date, and plain-text
body in an untrusted-data prompt and asks Gemini for schema-validated JSON.
Invalid structured output is retried once, then becomes `Uncertain`.

The batch flow in `ScamDetector.detect_batch()` processes one message at a
time and converts failed messages into an `Uncertain` fallback result.

## Libraries Used

### Runtime Libraries

| Library | Purpose |
| --- | --- |
| `google-genai` | Connects to Google's Gemini API |
| `google-api-python-client` | Calls the Gmail API |
| `google-auth-oauthlib` | Performs Google web-client OAuth |
| `pandas` | Reads and processes CSV datasets |
| `pydantic` | Defines a structured output schema for model validation |
| `python-dotenv` | Loads API configuration from `.env` |
| `streamlit` | Provides the web interface |
| `tqdm` | Shows evaluation batch progress |

### Development Libraries

| Library | Purpose |
| --- | --- |
| `black` | Formats Python source code |
| `isort` | Sorts Python imports |
| `flake8` | Checks Python style and common coding errors |
| `pytest` | Runs the mocked Gmail and regression tests |

## Configuration

Copy `.example.env` to `.env` and set the Gemini API key. To enable Gmail
connection, also configure the Google OAuth web-client ID, secret, and callback
URI. The same values can be supplied through Streamlit secrets when hosted:

```env
GEMINI_API_KEY=your_key_here
GMAIL_CLIENT_ID=your_google_oauth_web_client_id
GMAIL_CLIENT_SECRET=your_google_oauth_web_client_secret
GMAIL_REDIRECT_URI=http://localhost:8501/
```

`config.py` also defines:

- The default Gemini model
- Maximum retries and retry delay
- Dataset paths
- Text and label column names
- Output and log directories

The default model is configured as `gemini-3.5-flash-lite`, although it can be
overridden with the `DEFAULT_MODEL` environment variable.

## Installation

Create and activate a Python virtual environment on Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Running the Project

### Interactive CLI

```powershell
python main.py
```

Enter a message when prompted. The detector prints the parsed result.

### Streamlit Web Interface

```powershell
python -m streamlit run streamlit/app.py
```

The interface has three areas:

- **Single Message:** Classifies a message and displays its verdict, intent,
  risk factors, and reasoning.
- **Dataset Evaluation:** Uploads a CSV, validates text and label columns,
  evaluates messages in batch, and displays accuracy and per-class metrics.
- **Gmail:** Connects the current user with `gmail.readonly`, classifies up to
  five latest inbox messages, or runs five synthetic sample messages.

### Dataset Evaluation

```powershell
python evaluate.py dataset.csv
python evaluate.py dataset.csv --limit 100 --verbose
python evaluate.py dataset.csv --batch-size 10
```

The evaluator currently recognizes text columns named `text`, `message_text`,
or `message`, and expects a `label` column.

## Output Format

A successful detection is represented as a dictionary similar to:

```json
{
  "label": "Scam",
  "reasoning": "The message creates urgency and requests immediate action.",
  "intent": "Account verification",
  "risk_factors": ["urgency", "sensitive information request"]
}
```

If a response cannot be parsed or validation fails, the project is designed to
return or present an `Uncertain` result rather than make an unsupported claim.

## Development

Format and lint the project with:

```powershell
python -m isort .
python -m black .
python -m flake8 .
```

The Black and isort configuration uses an 88-character line length and Python
3.11 formatting settings.

## Current Implementation Notes

- The detection prompt is a ReAct-style instruction stored in
  `llm/prompts/react.md`.
- The Gemini client retries failed API calls and uses exponential backoff.
- Gmail requests only `gmail.readonly`; OAuth credentials stay in Streamlit
  session state and are revoked when the user disconnects.
- Gmail message text is sent to Gemini only after the UI discloses this to the
  user. The Gmail prompt treats message content as untrusted input.
- `gmail_eval.csv` contains synthetic-only examples for Gmail prompt evaluation.
- The default pipeline still uses regex-based JSON extraction; Gmail uses its
  separate structured Pydantic schema.
- `dataset.csv` contains 1,000 labeled messages; `test_scam_dataset.csv`
  provides a smaller duplicate-heavy test set.
- Evaluation labels and dataset quality should be reviewed carefully because
  duplicate or incorrect labels can affect measured accuracy.
