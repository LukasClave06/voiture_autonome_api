# wsgi.py
import sys, os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent     # .../deploy
sys.path.insert(0, str(BASE_DIR))              # ajoute deploy/ au PYTHONPATH

os.environ.setdefault("FLASK_APP", "app/api.py")

from app.api import app as application         # attendu par PythonAnywhere

