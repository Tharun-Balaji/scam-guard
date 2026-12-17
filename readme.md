install python in windows
```powershell
winget install -e --id Python.Python.3.13 --version 3.13.17
```


windows command to create venv
```powershell
py -3.13 -m venv .venv
```

To activate venv in git bash
```bash
source .venv/Scripts/activate
```

to install dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

to install development tools
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

to format and lint python files
```powershell
.\.venv\Scripts\python.exe -m isort .
.\.venv\Scripts\python.exe -m black .
.\.venv\Scripts\python.exe -m flake8 .
```

## Gmail phishing checks

The Streamlit app includes a Gmail tab that can read and classify the five
newest messages in the signed-in user's inbox. Gmail access uses Google's
official API and requests only the `gmail.readonly` OAuth scope. Messages are
never modified, sent, or deleted. The app sends each selected message's
sender, subject, date, and capped plain-text body to Gemini for classification;
do not connect an account if you do not consent to that processing.

OAuth credentials and Gmail tokens are not written to files or a database.
OAuth tokens are held in the current Streamlit session and are cleared when the
user disconnects. Disconnect also asks Google to revoke the token. Visitors can
try five synthetic sample emails without connecting Gmail.

### Google Cloud setup

1. Create or select a project in Google Cloud Console.
2. Enable the **Gmail API** for that project.
3. Configure the OAuth consent screen as an External app. During development,
   keep it in **Testing** mode and add each account that needs to sign in under
   **Test users**. Google may require additional verification before an app
   using Gmail's sensitive read-only scope can be published broadly.
4. Create an OAuth client ID with application type **Web application**.
5. Add the exact local and hosted callback URLs to **Authorized redirect URIs**:
   - Local: `http://localhost:8501/`
   - Hosted: `https://YOUR-APP-NAME.streamlit.app/`
6. Configure the app with the values from the OAuth client and set the redirect
   URI for the environment being used.

For local development, copy `.example.env` to `.env`, then set the real values:

```env
GEMINI_API_KEY=...
GMAIL_CLIENT_ID=...
GMAIL_CLIENT_SECRET=...
GMAIL_REDIRECT_URI=http://localhost:8501/
```

Never commit `.env` or paste credentials into source code. For a hosted
Streamlit deployment, add the same settings to the app's Streamlit secrets:

```toml
GEMINI_API_KEY = "..."
GMAIL_CLIENT_ID = "..."
GMAIL_CLIENT_SECRET = "..."
GMAIL_REDIRECT_URI = "https://YOUR-APP-NAME.streamlit.app/"
```

Register that hosted URL as an authorized redirect URI in Google Cloud. The
redirect URI must match exactly, including its trailing slash. Add test users
to the Google OAuth consent screen while the app remains in Testing mode.

Run the app with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py
```

### Gmail evaluation

The checked-in `gmail_eval.csv` contains synthetic examples only. Run its
evaluation with:

```powershell
.\.venv\Scripts\python.exe evaluate.py --source gmail
```

Or provide another CSV with `text,label` columns:

```powershell
.\.venv\Scripts\python.exe evaluate.py another_gmail_dataset.csv --source gmail
```

Gmail-source evaluation reports accuracy, per-class precision and recall, a
confusion matrix, and the row numbers of missed scams. It does not print the
message text. The existing dataset evaluation path remains the default.