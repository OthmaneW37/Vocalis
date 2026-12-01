import os
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SAMPLES = RACINE / "samples"


@pytest.fixture(autouse=True)
def dossier_isole(tmp_path, monkeypatch):
    """Chaque test écrit ses réglages et son historique dans un dossier jetable."""
    monkeypatch.setenv("VOCALIS_DOSSIER", str(tmp_path / "vocalis"))
    # Les tests ne doivent pas voir le vrai modèle rangé dans modeles/.
    import vocalis.moteurs.maison as maison
    monkeypatch.setattr(maison, "DOSSIER_PROJET", tmp_path / "modeles")
    return tmp_path / "vocalis"


@pytest.fixture(scope="session")
def qapp():
    import gc
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication
    existante = QApplication.instance()
    app = existante or QApplication([])
    # Le backend offscreen n'utilise pas la base des polices Windows. Fournir
    # une police réelle évite les glyphes vides dans les rendus de test.
    police = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts' / 'segoeui.ttf'
    if app.platformName() == 'offscreen' and police.is_file():
        QFontDatabase.addApplicationFont(str(police))
    yield app
    for fenetre in app.topLevelWidgets():
        fenetre.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    if existante is None:
        shiboken6.delete(app)
