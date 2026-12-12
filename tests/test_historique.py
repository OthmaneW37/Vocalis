"""Recherche et export (texte / CSV) de l'historique des dictées."""

from vocalis.historique import Historique, exporter_csv, exporter_texte
from vocalis.ui.fenetre import OngletHistorique


def test_recherche_historique_insensible_casse_et_accents():
    h = Historique()
    h.ajouter("Réunion demain à midi", "Whisper small", 2.0, 0.3)
    h.ajouter("Note sur le modèle maison", "Modèle maison", 1.5, 0.1)
    h.ajouter("Écoute active en réunion", "Whisper base", 3.0, 0.4)

    assert len(h.lister(recherche="réunion")) == 2
    assert len(h.lister(recherche="ÉCOUTE")) == 1
    assert [e.moteur for e in h.lister(recherche="maison")] == ["Modèle maison"]
    assert len(h.lister(limite=1, recherche="réunion")) == 1
    assert h.lister(recherche="introuvable") == []


def test_exports_texte_et_csv():
    h = Historique()
    assert exporter_texte([]) == ""
    assert exporter_csv([]).splitlines() == ["date;moteur;duree_audio_s;temps_calcul_s;texte"]

    h.ajouter("Bonjour; ligne 1\nligne 2", "Whisper small", 2.5, 0.4)
    entrees = h.lister()
    texte = exporter_texte(entrees)
    assert "Whisper small" in texte and "2.5 s" in texte and "Bonjour; ligne 1" in texte

    csv_brut = exporter_csv(entrees)
    assert csv_brut.startswith("date;moteur;duree_audio_s;temps_calcul_s;texte\n")
    assert '"Bonjour; ligne 1\nligne 2"' in csv_brut


def test_onglet_historique_filtrage_et_export(qapp, tmp_path):
    h = Historique()
    h.ajouter("Rapport de projet Vocalis", "Whisper small", 2.0, 0.3)
    h.ajouter("Liste de courses", "Whisper base", 1.0, 0.2)

    onglet = OngletHistorique(h)
    assert onglet.liste.count() == 2 and onglet.b_exporter.isEnabled()

    onglet.recherche.setText("vocalis")
    assert onglet.liste.count() == 1
    assert onglet.liste.item(0).text().startswith("Rapport de projet Vocalis")

    sortie_txt = tmp_path / "extrait.txt"
    sortie_csv = tmp_path / "extrait.csv"
    assert onglet.exporter_vers(sortie_txt) is True
    assert onglet.exporter_vers(sortie_csv) is True
    assert "Rapport de projet Vocalis" in sortie_txt.read_text(encoding="utf-8")
    assert "Liste de courses" not in sortie_txt.read_text(encoding="utf-8")
    brut_csv = sortie_csv.read_bytes()
    assert brut_csv.startswith(b"\xef\xbb\xbf")
    assert "Rapport de projet Vocalis" in brut_csv.decode("utf-8-sig")

    onglet.recherche.setText("aucunresultat")
    assert onglet.liste.count() == 0
    assert not onglet.b_exporter.isEnabled()
    assert onglet.b_vider.isEnabled()
    assert "recherche" in onglet.vide.text().lower()
