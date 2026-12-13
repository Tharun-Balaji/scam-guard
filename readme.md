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
```bash
python -m pip install -r requirements.txt
```