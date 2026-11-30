"""Démo Speech-to-Text et comparaison Whisper / Conformer maison.

Lancement : .venv\\Scripts\\python app.py puis http://127.0.0.1:7860.
Les modèles ne sont chargés qu'au moment de transcrire.
"""

import json
import tempfile
from pathlib import Path

import matplotlib

# La démo web produit des images : charger Qt dans un fil Gradio peut faire
# planter le processus sous Windows. Le notebook garde son propre backend.
matplotlib.use("Agg")

import gradio as gr

from stt.audio import charger_audio, infos_fichier
from stt.comparaison import CHOIX_MOTEURS, Mesure, comparer
from stt.features import figure_signal
from stt.parametres import MODELE_DEFAUT, MODELES, NOMS_LANGUES
from stt.resultat import vers_srt

ICI = Path(__file__).parent
SAMPLES = ICI / "samples"
REFERENCES = json.loads((SAMPLES / "references.json").read_text(encoding="utf-8"))
LANGUES = {"Détection automatique": None, "Français": "fr", "Anglais": "en",
           "Arabe": "ar", "Espagnol": "es"}
TACHES = {"Transcrire": "transcribe", "Traduire en anglais": "translate"}


def afficher_mesure(mesure: Mesure | None, dossier: Path, identifiant: str):
    """Texte, détails, score, segments et SRT d'un moteur."""
    if mesure is None:
        return "", "", "", [], None
    if mesure.erreur:
        return "", mesure.erreur, "", [], None
    res = mesure.resultat
    details = (f"Langue : {NOMS_LANGUES.get(res.langue, res.langue)} · "
               f"Audio : {res.duree_audio:.2f} s · "
               f"Transcription : {res.temps_calcul:.3f} s · "
               f"Facteur temps réel : {res.facteur_temps_reel:.3f}")
    if res.probas_langues:
        details += "\nLangues estimées : " + " · ".join(
            f"{NOMS_LANGUES.get(code, code)} {proba:.1%}"
            for code, proba in res.probas_langues[:3])
    score = "Ajoute le texte attendu pour mesurer le WER."
    if mesure.score is not None:
        w = mesure.score
        score = (f"**WER : {w['wer']:.1%}** — {w['substitutions']} substitution(s), "
                 f"{w['suppressions']} suppression(s), {w['insertions']} insertion(s) "
                 f"sur {w['mots_reference']} mots de référence.")
    segments = [[f"{d or 0:.2f}", f"{f if f is not None else res.duree_audio:.2f}", t]
                for d, f, t in res.segments]
    srt = dossier / f"{identifiant}.srt"
    srt.write_text(vers_srt(res.segments, res.duree_audio), encoding="utf-8")
    return res.texte, details, score, segments, str(srt)


def traiter(chemin, choix_moteur, nom_modele, choix_langue, choix_tache, reference):
    if not chemin:
        raise gr.Error("Importe un fichier audio ou enregistre-toi au micro.")
    try:
        infos = infos_fichier(chemin)
        audio = charger_audio(chemin)
        mesures = comparer(audio, CHOIX_MOTEURS[choix_moteur], nom_modele,
                           LANGUES[choix_langue], TACHES[choix_tache], reference or "")
        figure = figure_signal(audio, titre=f"Signal — {Path(chemin).name}")
    except Exception as e:
        raise gr.Error(str(e)) from e

    # Un dossier par demande : des audios de même nom ne s'écrasent pas.
    dossier = Path(tempfile.mkdtemp(prefix="vocalis-comparaison-"))
    whisper = next((m for m in mesures if m.moteur.startswith("Whisper")), None)
    maison = next((m for m in mesures if m.moteur == "Modèle maison"), None)
    tableau = []
    for m in mesures:
        res = m.resultat
        tableau.append([m.moteur, "Erreur" if m.erreur else "OK",
                        f"{res.temps_calcul:.3f}" if res else "—",
                        f"{res.facteur_temps_reel:.3f}" if res else "—",
                        f"{m.score['wer']:.1%}" if m.score is not None else "—"])
    rapport = dossier / "comparaison.json"
    rapport.write_text(json.dumps({
        "fichier": Path(chemin).name, "audio_source": infos,
        "reference": reference or "", "langue": LANGUES[choix_langue],
        "tache": TACHES[choix_tache], "temps_exclut_chargement": True,
        "mesures": [m.vers_dict() for m in mesures],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return (*afficher_mesure(whisper, dossier, "whisper"),
            *afficher_mesure(maison, dossier, "maison"), tableau, str(rapport), figure)


def reference_exemple(chemin):
    return REFERENCES.get(Path(chemin).name, "") if chemin else ""


def changer_moteur(choix):
    avec_maison = choix != "Whisper"
    langue = gr.update(value="Français", interactive=False) if avec_maison else gr.update(interactive=True)
    tache = gr.update(value="Transcrire", interactive=False) if avec_maison else gr.update(interactive=True)
    return (langue, tache, gr.update(interactive=choix != "Modèle maison"),
            gr.update(visible=choix != "Modèle maison"),
            gr.update(visible=choix != "Whisper"))


def bloc_resultat(titre):
    gr.Markdown(f"### {titre}")
    texte = gr.Textbox(lines=6, label="Transcription", buttons=["copy"], interactive=False)
    details = gr.Textbox(label="Détails / message du moteur", interactive=False)
    score = gr.Markdown()
    segments = gr.Dataframe(headers=["Début (s)", "Fin (s)", "Texte"],
                            label="Segments horodatés", wrap=True, interactive=False)
    srt = gr.File(label="Sous-titres (.srt)", interactive=False)
    return [texte, details, score, segments, srt]


with gr.Blocks(title="Vocalis — comparaison des moteurs") as demo:
    gr.Markdown(
        "# Vocalis — de la voix au texte\n"
        "Transcris un enregistrement avec Whisper, le modèle maison, ou compare les deux "
        "sur le même audio. Le modèle maison reconnaît uniquement le français et ne traduit pas."
    )
    with gr.Row():
        entree = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Enregistrement")
        with gr.Column():
            moteur = gr.Radio(list(CHOIX_MOTEURS), value="Whisper", label="Moteur")
            modele = gr.Dropdown(list(MODELES), value=MODELE_DEFAUT, label="Modèle Whisper")
            langue = gr.Dropdown(list(LANGUES), value="Français", label="Langue")
            tache = gr.Radio(list(TACHES), value="Transcrire", label="Tâche")
    reference = gr.Textbox(lines=3, label="Texte attendu (optionnel, pour le WER)",
                           placeholder="Écris exactement les mots prononcés dans l'enregistrement.")
    bouton = gr.Button("Transcrire / comparer", variant="primary")
    gr.Markdown(
        "Les temps mesurent la transcription, hors chargement du modèle. "
        "Le WER mesure les erreurs sur les mots : plus il est bas, mieux c'est. "
        "Sans texte attendu, aucun WER n'est calculé. Pour comparer les moteurs, utilise un audio français."
    )
    with gr.Row():
        with gr.Column() as colonne_whisper:
            sorties_whisper = bloc_resultat("Whisper")
        with gr.Column(visible=False) as colonne_maison:
            sorties_maison = bloc_resultat("Modèle maison")
    tableau = gr.Dataframe(headers=["Moteur", "État", "Transcription (s)",
                                     "Facteur temps réel", "WER"],
                             label="Bilan", interactive=False, wrap=True)
    rapport = gr.File(label="Télécharger les résultats (.json)", interactive=False)
    figure = gr.Plot(label="Signal et spectrogramme")
    gr.Examples(examples=[[str(SAMPLES / f)] for f in REFERENCES if (SAMPLES / f).exists()],
                inputs=[entree], label="Enregistrements de test")
    entree.change(reference_exemple, inputs=[entree], outputs=[reference])
    moteur.change(changer_moteur, inputs=[moteur],
                   outputs=[langue, tache, modele, colonne_whisper, colonne_maison])
    bouton.click(traiter, inputs=[entree, moteur, modele, langue, tache, reference],
                 outputs=[*sorties_whisper, *sorties_maison, tableau, rapport, figure],
                 concurrency_limit=1)

if __name__ == "__main__":
    demo.launch()
