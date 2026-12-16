"""Réglages de l'app, enregistrés en JSON dans le dossier de données."""

import json
import math
from dataclasses import asdict, dataclass, field, fields

from .chemins import dossier_donnees
from .direct import (DUREE_FENETRE_S, FENETRE_MAX_S, FENETRE_MIN_S,
                     INTERVALLE_DEFAUT_S, INTERVALLE_MAX_S, INTERVALLE_MIN_S)
from .relecture import MODELE_RELECTURE_DEFAUT

MODES = ("maintenir", "basculer")
MOTEURS = ("pro", "maison")
MODELES_PRO = ("base", "small", "large-v3-turbo")
FAISCEAU_MIN = 1
FAISCEAU_MAX = 10


@dataclass
class Reglages:
    raccourci: str = "ctrl+space"
    mode: str = "maintenir"            # "maintenir" | "basculer"
    moteur: str = "pro"                # "pro" | "maison"
    modele_pro: str = "small"
    langue: str | None = "fr"          # None = détection automatique
    micro: int | None = None           # None = micro par défaut de Windows
    coller: bool = True                # coller dans la fenêtre active
    demarrage_auto: bool = False
    commandes_vocales: bool = False     # ponctuation et retours à la ligne en français
    corrections: dict[str, str] = field(default_factory=dict)
    corrections_actives: bool = True
    apercu_direct: bool = False
    apercu_intervalle_s: float = INTERVALLE_DEFAUT_S
    apercu_fenetre_s: float = DUREE_FENETRE_S
    faisceau_maison: int = 1
    relecture_ia: bool = False         # seconde passe optionnelle via Ollama local
    modele_relecture: str = MODELE_RELECTURE_DEFAUT

    @staticmethod
    def chemin():
        return dossier_donnees() / "reglages.json"

    @classmethod
    def charger(cls) -> "Reglages":
        """Lit le fichier ; toute valeur absente, inconnue ou invalide retombe
        sur sa valeur par défaut, sans jamais lever."""
        try:
            brut = json.loads(cls.chemin().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(brut, dict):
            return cls()
        connus = {f.name for f in fields(cls)}
        reglages = cls(**{k: v for k, v in brut.items() if k in connus})
        return reglages._valide()

    def _valide(self) -> "Reglages":
        defaut = Reglages()
        if self.mode not in MODES:
            self.mode = defaut.mode
        if self.moteur not in MOTEURS:
            self.moteur = defaut.moteur
        if self.modele_pro not in MODELES_PRO:
            self.modele_pro = defaut.modele_pro
        if not isinstance(self.raccourci, str) or not self.raccourci.strip():
            self.raccourci = defaut.raccourci
        if not (self.langue is None or isinstance(self.langue, str)):
            self.langue = defaut.langue
        if not (self.micro is None or isinstance(self.micro, int)):
            self.micro = None
        self.coller = bool(self.coller)
        self.demarrage_auto = bool(self.demarrage_auto)
        if not isinstance(self.commandes_vocales, bool):
            self.commandes_vocales = defaut.commandes_vocales
        if not isinstance(self.corrections, dict):
            self.corrections = {}
        self.corrections = {k.strip(): v for k, v in self.corrections.items()
                            if isinstance(k, str) and k.strip() and isinstance(v, str)}
        if not isinstance(self.corrections_actives, bool):
            self.corrections_actives = True
        if not isinstance(self.apercu_direct, bool):
            self.apercu_direct = False
        if (isinstance(self.apercu_intervalle_s, bool)
                or not isinstance(self.apercu_intervalle_s, (int, float))
                or not math.isfinite(self.apercu_intervalle_s)
                or not (INTERVALLE_MIN_S <= self.apercu_intervalle_s <= INTERVALLE_MAX_S)):
            self.apercu_intervalle_s = defaut.apercu_intervalle_s
        else:
            self.apercu_intervalle_s = float(self.apercu_intervalle_s)
        if (isinstance(self.apercu_fenetre_s, bool)
                or not isinstance(self.apercu_fenetre_s, (int, float))
                or not math.isfinite(self.apercu_fenetre_s)
                or not (FENETRE_MIN_S <= self.apercu_fenetre_s <= FENETRE_MAX_S)):
            self.apercu_fenetre_s = defaut.apercu_fenetre_s
        else:
            self.apercu_fenetre_s = float(self.apercu_fenetre_s)
        if (isinstance(self.faisceau_maison, bool)
                or not isinstance(self.faisceau_maison, int)
                or not (FAISCEAU_MIN <= self.faisceau_maison <= FAISCEAU_MAX)):
            self.faisceau_maison = defaut.faisceau_maison
        if not isinstance(self.relecture_ia, bool):
            self.relecture_ia = defaut.relecture_ia
        if not isinstance(self.modele_relecture, str) or not self.modele_relecture.strip():
            self.modele_relecture = defaut.modele_relecture
        else:
            self.modele_relecture = self.modele_relecture.strip()
        return self

    def enregistrer(self) -> None:
        self.chemin().write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
