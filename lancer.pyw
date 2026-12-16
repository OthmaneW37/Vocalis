"""Lance Vocalis sans fenêtre de console (double-clic, ou démarrage de Windows)."""

import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
PYTHON_VENV = RACINE / ".venv" / "Scripts" / "pythonw.exe"

# En cas de double-clic depuis l'Explorateur Windows, Windows utilise le Python
# système (sans PySide6) : on délègue automatiquement au `.venv` du projet.
if PYTHON_VENV.is_file():
    venv_racine = (RACINE / ".venv").resolve()
    try:
        dans_venv = Path(sys.prefix).resolve() == venv_racine
    except OSError:
        dans_venv = False
    if not dans_venv:
        subprocess.Popen([str(PYTHON_VENV), str(Path(__file__).resolve()), *sys.argv[1:]],
                         cwd=str(RACINE))
        sys.exit(0)

sys.path.insert(0, str(RACINE))

try:
    from vocalis.app import main  # noqa: E402
except Exception as erreur:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            0,
            f"Impossible de démarrer Vocalis :\n{erreur}\n\n"
            "Installe l'environnement avec :\n"
            "py -3.12 -m venv .venv\n"
            ".venv\\Scripts\\python -m pip install -r requirements-app.txt",
            "Vocalis — Erreur de démarrage",
            0x10,
        )
    except Exception:
        pass
    raise

sys.exit(main())
