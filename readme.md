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