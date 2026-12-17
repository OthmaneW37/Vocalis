"""Charte visuelle de Vocalis : palette, polices, feuille de style et icône.

Papier crème, encre mate et un seul accent orange. Le noir est réservé au
signal : écrans audio, pastille et façade pendant l'écoute.
"""

import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

from stt.palette import SPECTRE

_ASSETS = Path(__file__).resolve().parent / "assets"
_BAS = (_ASSETS / "chevron_bas.svg").as_posix()
_HAUT = (_ASSETS / "chevron_haut.svg").as_posix()

# --- Mode clair --------------------------------------------------------------
PAPIER = "#F4F1EA"
PAPIER_DENSE = "#EAE5DA"
SABLE = "#DDD7CA"
GRILLE = "#E6E1D6"
ENCRE = "#141413"
PIERRE = "#57534E"
GRIS_CHAUD = "#8C857B"

# --- Accent : signal audio ---------------------------------------------------
ORANGE = "#EA580C"
ORANGE_HOVER = "#C2410C"
ORANGE_FONCE = "#9A3412"
ORANGE_PAPIER = "#FDECE2"

# --- Mode sombre : écrans, pastille, écoute ----------------------------------
CHARBON = "#141413"
CHARBON_DOUX = "#22211F"
ANTHRACITE = "#3A3834"
BLANC = "#FFFFFF"
PIERRE_CLAIR = "#D6D3D1"
PIERRE_DOUX = "#A8A29E"


def melange(a, b, t: float) -> QColor:
    """Couleur intermédiaire entre `a` (t = 0) et `b` (t = 1)."""
    a, b, t = QColor(a), QColor(b), max(0.0, min(1.0, t))
    return QColor(*(round(x + (y - x) * t) for x, y in
                    zip(a.getRgb(), b.getRgb())))


def _construire_table() -> list[QColor]:
    etapes = len(SPECTRE) - 1
    table = []
    for i in range(256):
        position = i / 255 * etapes
        k = min(int(position), etapes - 1)
        table.append(melange(SPECTRE[k], SPECTRE[k + 1], position - k))
    return table


TABLE_SPECTRE = _construire_table()


def couleur_spectre(niveau: float) -> QColor:
    """Couleur du dégradé acoustique pour un niveau 0..1."""
    return TABLE_SPECTRE[int(max(0.0, min(1.0, niveau)) * 255)]


def mono(taille: float, gras: bool = False) -> QFont:
    """Consolas : mesures, durées, raccourcis."""
    police = QFont("Consolas")
    police.setPointSizeF(taille)
    police.setBold(gras)
    return police


def sans(taille: float, gras: bool = False) -> QFont:
    """Segoe UI : titres, commandes et texte dicté."""
    police = QFont("Segoe UI")
    police.setPointSizeF(taille)
    police.setBold(gras)
    return police


def animations_actives() -> bool:
    """Respecte « Effets d'animation » dans les paramètres de Windows."""
    if sys.platform != "win32":
        return True
    actif = ctypes.c_int(1)
    SPI_GETCLIENTAREAANIMATION = 0x1042
    ctypes.windll.user32.SystemParametersInfoW(
        SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(actif), 0)
    return bool(actif.value)


def teinter_barre_titre(fenetre, fond: str, texte: str) -> None:
    """Accorde la barre de titre native à la charte (Windows 11, sinon sans effet)."""
    if sys.platform != "win32":
        return
    DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR = 35, 36
    for attribut, couleur in ((DWMWA_CAPTION_COLOR, fond), (DWMWA_TEXT_COLOR, texte)):
        c = QColor(couleur)
        valeur = ctypes.c_int(c.red() | c.green() << 8 | c.blue() << 16)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(int(fenetre.winId())), attribut, ctypes.byref(valeur), 4)


FEUILLE = f"""
QWidget {{
    background: {PAPIER};
    color: {ENCRE};
    font-family: 'Segoe UI';
    font-size: 10pt;
}}
QLabel, QScrollArea {{ background: transparent; border: none; }}

/* Textes */
QLabel#titre {{ font-size: 27pt; font-weight: 700; }}
QLabel#groupe {{ font-size: 13pt; font-weight: 700; }}
QLabel#doux {{ color: {PIERRE}; }}
QLabel#mesure {{ font-family: 'Consolas'; font-size: 10pt; color: {PIERRE}; }}
QLabel#vide {{ font-size: 17pt; font-weight: 700; color: {ENCRE}; }}
QLabel#erreur {{ color: {ORANGE_FONCE}; font-weight: 600; }}
QLabel#alerte {{ background: {ORANGE_PAPIER}; color: {ORANGE_FONCE}; padding: 10px 12px; }}
QFrame#filet {{ background: {SABLE}; border: none; }}
QFrame#filet_fort {{ background: {ENCRE}; border: none; }}

/* Champs : une ligne d'écriture, pas une boîte */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {GRIS_CHAUD};
    border-radius: 0;
    padding: 7px 2px;
    min-height: 20px;
    selection-background-color: {ORANGE};
    selection-color: {BLANC};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-bottom-color: {ENCRE};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-bottom: 2px solid {ORANGE};
    padding-bottom: 6px;
}}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {GRIS_CHAUD};
    border-bottom-color: {SABLE};
}}
QLineEdit#mono, QSpinBox, QDoubleSpinBox {{ font-family: 'Consolas'; font-size: 11pt; }}
QLineEdit#recherche {{ font-size: 13pt; padding: 9px 0; }}

QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{_BAS}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: {BLANC};
    border: 1px solid {ENCRE};
    outline: 0;
    selection-background-color: {ORANGE_PAPIER};
    selection-color: {ENCRE};
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background: transparent; border: none; width: 22px;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{ background: {PAPIER_DENSE}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{_HAUT}"); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{_BAS}"); width: 10px; height: 10px; }}

/* Zones de texte : la page elle-même */
QPlainTextEdit {{
    background: transparent;
    border: none;
    padding: 0;
    selection-background-color: {ORANGE};
    selection-color: {BLANC};
}}
QPlainTextEdit#dictee {{ font-size: 18pt; }}
QPlainTextEdit#dictee[provisoire="true"] {{ color: {GRIS_CHAUD}; }}
QPlainTextEdit#assemble {{ font-size: 11pt; color: {PIERRE}; }}

/* Boutons */
QPushButton {{
    background: transparent;
    color: {ENCRE};
    border: 1px solid {GRIS_CHAUD};
    border-radius: 3px;
    padding: 8px 16px;
    font-weight: 600;
}}
QPushButton:hover {{ border-color: {ENCRE}; background: {PAPIER_DENSE}; }}
QPushButton:pressed {{ background: {SABLE}; }}
QPushButton:focus {{ border-color: {ORANGE}; }}
QPushButton:disabled {{ color: {GRIS_CHAUD}; border-color: {SABLE}; background: transparent; }}

QPushButton#principal {{ background: {ENCRE}; color: {BLANC}; border-color: {ENCRE}; padding: 8px 20px; }}
QPushButton#principal:hover {{ background: {ANTHRACITE}; border-color: {ANTHRACITE}; }}
QPushButton#principal:pressed {{ background: {CHARBON_DOUX}; }}
QPushButton#principal:focus {{ border-color: {ORANGE}; }}

QPushButton#principal:disabled {{
    background: {PAPIER_DENSE}; color: {GRIS_CHAUD}; border-color: {PAPIER_DENSE};
}}

QPushButton#discret {{ border-color: transparent; color: {PIERRE}; padding: 8px 10px; }}
QPushButton#discret:hover {{ color: {ORANGE_FONCE}; background: {ORANGE_PAPIER}; }}
QPushButton#discret:focus {{ border-color: {ORANGE}; }}
QPushButton#discret:disabled {{ color: {GRIS_CHAUD}; }}

/* Sélecteur segmenté */
QPushButton#segment {{
    border: 1px solid {GRIS_CHAUD}; border-right: none; border-radius: 0;
    padding: 7px 8px; color: {PIERRE};
}}
QPushButton#segment[place="fin"] {{ border-right: 1px solid {GRIS_CHAUD}; }}
QPushButton#segment:hover {{ background: {PAPIER_DENSE}; color: {ENCRE}; }}
QPushButton#segment:checked {{ background: {ENCRE}; color: {BLANC}; }}
QPushButton#segment:focus {{ border-bottom: 2px solid {ORANGE}; padding-bottom: 6px; }}

/* Listes et tableaux : des filets, pas de cadre */
QListWidget, QTableWidget {{
    background: transparent;
    border: none;
    outline: 0;
    gridline-color: transparent;
    selection-background-color: {ORANGE_PAPIER};
    selection-color: {ENCRE};
}}
QTableWidget::item {{ border-bottom: 1px solid {SABLE}; padding: 8px 12px 8px 0; }}
QTableWidget::item:selected {{ background: {ORANGE_PAPIER}; color: {ENCRE}; }}
QTableWidget QLineEdit {{ background: {BLANC}; border: none; border-bottom: 2px solid {ORANGE}; padding: 0 4px; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{
    background: {PAPIER};
    color: {PIERRE};
    padding: 8px 12px 8px 4px;
    border: none;
    border-bottom: 1px solid {ENCRE};
}}

/* Défilement */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {SABLE}; min-height: 32px; margin: 0 3px; border-radius: 2px; }}
QScrollBar::handle:vertical:hover {{ background: {GRIS_CHAUD}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {SABLE}; min-width: 32px; margin: 3px 0; border-radius: 2px; }}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}

/* Menu de la zone de notification et infobulles */
QMenu {{ background: {CHARBON}; color: {BLANC}; border: 1px solid {ANTHRACITE}; padding: 6px 0; }}
QMenu::item {{ background: transparent; padding: 8px 28px 8px 18px; }}
QMenu::item:selected {{ background: {ORANGE}; color: {BLANC}; }}
QMenu::separator {{ height: 1px; background: {ANTHRACITE}; margin: 6px 0; }}
QToolTip {{ background: {CHARBON}; color: {BLANC}; border: 1px solid {ANTHRACITE}; padding: 6px 8px; }}
"""


def dessiner_marque(p: QPainter, zone: QRectF, trait, signal) -> None:
    """Le V de Vocalis : sept barres d'une onde, la plus basse en orange."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    pas = zone.width() / 6.5
    hauteur, course = zone.height() * 0.46, zone.height() * 0.54
    for i in range(7):
        p.setBrush(QColor(signal if i == 3 else trait))
        y = zone.top() + course * (1 - abs(i - 3) / 3)
        p.drawRect(QRectF(zone.left() + i * pas, y, pas * 0.5, hauteur))
    p.restore()


def icone(ecoute: bool = False) -> QIcon:
    """Icône de l'app ; fond orange pendant l'écoute."""
    image = QPixmap(64, 64)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(ORANGE if ecoute else CHARBON))
    p.drawRoundedRect(QRectF(0, 0, 64, 64), 8, 8)
    dessiner_marque(p, QRectF(12, 12, 42, 40), BLANC, CHARBON if ecoute else ORANGE)
    p.end()
    return QIcon(image)
