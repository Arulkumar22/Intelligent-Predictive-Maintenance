from pathlib import Path
from pathlib import Path

# Define the project directory
BASE_DIR = Path(".")

# Define the folders
folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "models",
    "frontend"
]

# Create folders
for folder in folders:
    (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)

# Create main.py
(BASE_DIR / "main.py").touch()
