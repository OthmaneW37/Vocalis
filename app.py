"""Démo Speech-to-Text et comparaison Whisper / Conformer maison.

Lancement : .venv\\Scripts\\python app.py puis http://127.0.0.1:7860.
Les modèles ne sont chargés qu'au moment de transcrire.
"""

import base64
import io
import json
import tempfile
from pathlib import Path

import matplotlib

# La démo web produit des images : charger Qt dans un fil Gradio peut faire
# planter le processus sous Windows. Le notebook garde son propre backend.
matplotlib.use("Agg")

import gradio as gr
import numpy as np

from stt.audio import charger_audio, infos_fichier
from stt.comparaison import CHOIX_MOTEURS, Mesure, comparer
from stt.features import figure_signal
from stt.palette import SPECTRE
from stt.parametres import MODELE_DEFAUT, MODELES, NOMS_LANGUES
from stt.resultat import vers_srt
from vocalis.spectre import NB_BANDES, spectrogramme

ICI = Path(__file__).parent
SAMPLES = ICI / "samples"
REFERENCES = json.loads((SAMPLES / "references.json").read_text(encoding="utf-8"))
LANGUES = {"Détection automatique": None, "Français": "fr", "Anglais": "en",
           "Arabe": "ar", "Espagnol": "es"}
TACHES = {"Transcrire": "transcribe", "Traduire en anglais": "translate"}


PAPIER, PAPIER_DENSE, SABLE = "#F4F1EA", "#EAE5DA", "#DDD7CA"
ENCRE, PIERRE, GRIS_CHAUD = "#141413", "#57534E", "#8C857B"
ORANGE, ORANGE_PROFOND, ORANGE_PAPIER = "#EA580C", "#C2410C", "#FDECE2"


def _theme():
    valeurs = dict(
        body_background_fill=PAPIER, body_text_color=ENCRE, body_text_color_subdued=PIERRE,
        background_fill_primary=PAPIER, background_fill_secondary=PAPIER_DENSE,
        border_color_primary=SABLE, border_color_accent=ORANGE,
        color_accent_soft=ORANGE_PAPIER, link_text_color=ORANGE_PROFOND,
        block_background_fill=PAPIER, block_border_color=SABLE, block_border_width="0px",
        block_shadow="none", block_label_background_fill=PAPIER,
        block_label_border_width="0px", block_label_text_color=PIERRE,
        block_title_text_color=PIERRE, block_title_text_weight="400",
        input_background_fill="#FFFFFF", input_border_color=SABLE,
        input_border_color_focus=ORANGE, input_placeholder_color=GRIS_CHAUD,
        input_shadow="none", input_shadow_focus="none", input_border_width="1px",
        checkbox_background_color="#FFFFFF", checkbox_background_color_selected=ORANGE,
        checkbox_border_color=GRIS_CHAUD, checkbox_border_color_selected=ORANGE,
        checkbox_label_background_fill="transparent",
        checkbox_label_background_fill_hover=PAPIER_DENSE,
        checkbox_label_background_fill_selected=ENCRE,
        checkbox_label_text_color_selected="#FFFFFF", checkbox_label_border_color=GRIS_CHAUD,
        button_primary_background_fill=ORANGE, button_primary_text_color="#FFFFFF",
        button_primary_background_fill_hover=ORANGE_PROFOND,
        button_primary_border_color=ORANGE,
        button_secondary_background_fill="transparent", button_secondary_text_color=ENCRE,
        button_secondary_background_fill_hover=PAPIER_DENSE,
        button_secondary_border_color=GRIS_CHAUD,
        table_border_color=SABLE, table_even_background_fill=PAPIER,
        table_odd_background_fill=PAPIER, shadow_drop="none", shadow_drop_lg="none",
    )
    theme = gr.themes.Base(
        primary_hue="orange", neutral_hue="stone", radius_size="none",
        font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"])
    # La charte n'a qu'un mode : le thème sombre du navigateur reçoit les mêmes couleurs.
    connus = theme.set.__code__.co_varnames
    return theme.set(**valeurs, **{f"{k}_dark": v for k, v in valeurs.items()
                                   if f"{k}_dark" in connus})


THEME_VOCALIS = _theme()

CSS_VOCALIS = """
.gradio-container { max-width: none !important; padding: 0 !important; }
.gradio-container main, .gradio-container .main { padding: 0 !important; max-width: none !important; }
.voc-page { max-width: 1240px; margin: 0 auto; padding: 0 36px 56px; gap: 28px !important; }
.gradio-container .html-container { padding: 0 !important; }
.voc-texte, .voc-details { padding: 0 !important; }
footer { padding: 16px 36px !important; }

/* Ouverture : un vrai spectrogramme du projet, bord à bord */
.voc-ecran { position: relative; height: 270px; background: #141413; overflow: hidden; }
.voc-ecran img { display: block; width: 100%; height: 100%; image-rendering: pixelated; }
.voc-ecran figcaption {
    position: absolute; right: 0; bottom: 0; padding: 7px 14px; background: #141413;
    color: #A8A29E; font: 12px Consolas, monospace;
}
.voc-tete { padding: 32px 0 4px; }
.voc-tete svg { display: block; margin-bottom: 18px; }
.voc-tete h1 {
    font-size: clamp(34px, 4.6vw, 60px); line-height: 1.02; font-weight: 700;
    letter-spacing: -.025em; margin: 0; color: #141413; text-wrap: balance;
}
.voc-tete p { font-size: 17px; line-height: 1.55; color: #57534E; max-width: 62ch; margin: 18px 0 0; }

.voc-partie { border-top: 1px solid #141413; padding-top: 16px; }
.voc-partie h2 { font-size: 24px; font-weight: 700; margin: 0; color: #141413; }
.voc-partie p { margin: 4px 0 0; color: #57534E; max-width: 72ch; }
.voc-moteur { font-size: 20px; font-weight: 700; margin: 0; color: #141413; }

.voc-audio { border: 1px solid #8C857B !important; }
.voc-lancer { min-height: 56px; font-size: 17px !important; font-weight: 700 !important; }
.voc-lancer:active { background: #9A3412 !important; }
button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 2px solid #EA580C !important; outline-offset: 2px;
}

/* Résultats : le texte d'abord, la mesure en grand, le reste en petit */
.voc-texte textarea {
    font-size: 20px !important; line-height: 1.45 !important; background: transparent !important;
    border: 0 !important; padding: 0 !important; color: #141413 !important;
    -webkit-text-fill-color: #141413; opacity: 1 !important;
}
.voc-details textarea {
    font: 13px/1.6 Consolas, monospace !important; background: transparent !important;
    border: 0 !important; padding: 0 !important; color: #57534E !important;
    -webkit-text-fill-color: #57534E; opacity: 1 !important;
}
.voc-score h3 {
    font: 700 52px/1 Consolas, monospace !important; color: #EA580C !important;
    letter-spacing: -.03em; margin: 0 0 6px !important;
}
.voc-score p { color: #57534E; margin: 0; }
.voc-page table { font-family: Consolas, monospace; font-size: 13px; }
.voc-resultats { gap: 28px !important; }
@media (max-width: 720px) {
    .voc-page { padding: 0 18px 40px; }
    .voc-ecran { height: 180px; }
}
"""


def _image_signal(chemin: Path, interligne: int = 3) -> str:
    """Spectrogramme d'un enregistrement du projet, en PNG intégré à la page."""
    from PIL import Image

    niveaux = spectrogramme(charger_audio(str(chemin)), 900)[::-1]
    bornes = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in SPECTRE], float)
    position = niveaux * (len(SPECTRE) - 1)
    pixels = np.stack([np.interp(position, np.arange(len(SPECTRE)), bornes[:, k])
                       for k in range(3)], axis=-1)
    pixels = np.repeat(pixels, interligne, axis=0)
    pixels[interligne - 1::interligne] = bornes[0]      # une ligne lisible par bande Mel
    tampon = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(tampon, "PNG")
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()


def _marque(hauteur: int = 34) -> str:
    """Le V de Vocalis : les sept barres de l'icône de l'application."""
    barres = "".join(
        f'<rect x="{i * 6}" y="{18 * (1 - abs(i - 3) / 3):.1f}" width="3" height="15" '
        f'fill="{ORANGE if i == 3 else ENCRE}"/>' for i in range(7))
    return f'<svg viewBox="0 0 39 33" height="{hauteur}" role="img" aria-label="Vocalis">{barres}</svg>'


def _entete() -> str:
    exemple = SAMPLES / "exemple_fr.wav"
    ecran = ""
    if exemple.exists():
        ecran = (f'<figure class="voc-ecran" style="margin:0"><img src="{_image_signal(exemple)}" '
                 f'alt="Spectrogramme de {exemple.name}">'
                 f'<figcaption>{exemple.name}, vu sur {NB_BANDES} bandes Mel</figcaption></figure>')
    return ecran


def _partie(titre: str, texte: str = "") -> str:
    return (f'<div class="voc-partie"><h2>{titre}</h2>'
            + (f"<p>{texte}</p>" if texte else "") + "</div>")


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
        score = (f"### {w['wer']:.1%}\n\nde mots faux (WER) : {w['substitutions']} substitution(s), "
                 f"{w['suppressions']} suppression(s), {w['insertions']} insertion(s) "
                 f"sur {w['mots_reference']} mots.")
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
        figure = figure_signal(audio, titre=f"Forme d'onde de {Path(chemin).name}")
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


def bloc_resultat(titre: str):
    gr.HTML(f'<h3 class="voc-moteur">{titre}</h3>')
    texte = gr.Textbox(lines=3, label="Transcription", buttons=["copy"], interactive=False,
                       elem_classes=["voc-texte"])
    score = gr.Markdown(elem_classes=["voc-score"])
    details = gr.Textbox(label="Mesures", interactive=False, elem_classes=["voc-details"])
    segments = gr.Dataframe(headers=["Début (s)", "Fin (s)", "Texte"],
                            label="Segments horodatés", wrap=True, interactive=False)
    srt = gr.File(label="Sous-titres (.srt)", interactive=False)
    return [texte, details, score, segments, srt]


with gr.Blocks(title="Vocalis, comparaison des moteurs") as demo:
    gr.HTML(_entete(), padding=False)
    with gr.Column(elem_classes=["voc-page"]):
        gr.HTML(f'<div class="voc-tete">{_marque()}<h1>Un enregistrement, deux moteurs.</h1>'
                "<p>Whisper et le modèle maison, un Conformer entraîné de zéro sur le français, "
                "transcrivent le même signal. Compare leurs textes, leurs erreurs et leur "
                "vitesse.</p></div>", padding=False)

        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                entree = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                  label="Enregistrement", elem_classes=["voc-audio"],
                                  waveform_options=gr.WaveformOptions(
                                      waveform_color=GRIS_CHAUD, waveform_progress_color=ORANGE))
                gr.Examples(examples=[[str(SAMPLES / f)] for f in REFERENCES
                                      if (SAMPLES / f).exists()],
                            inputs=[entree], label="Ou un enregistrement du projet")
                reference = gr.Textbox(
                    lines=2, label="Texte attendu (facultatif, sert à compter les erreurs)",
                    placeholder="Écris exactement les mots prononcés dans l'enregistrement.")
            with gr.Column(scale=2):
                moteur = gr.Radio(list(CHOIX_MOTEURS), value="Whisper", label="Moteur",
                                  info="Le modèle maison reconnaît uniquement le français.")
                modele = gr.Dropdown(list(MODELES), value=MODELE_DEFAUT, label="Modèle Whisper")
                langue = gr.Dropdown(list(LANGUES), value="Français", label="Langue")
                tache = gr.Radio(list(TACHES), value="Transcrire", label="Tâche")
                bouton = gr.Button("Transcrire", variant="primary", elem_classes=["voc-lancer"])

        with gr.Column(visible=False, elem_classes=["voc-resultats"]) as resultats:
            gr.HTML(_partie("Ce que chaque moteur a entendu"), padding=False)
            with gr.Row(equal_height=False):
                with gr.Column() as colonne_whisper:
                    sorties_whisper = bloc_resultat("Whisper")
                with gr.Column(visible=False) as colonne_maison:
                    sorties_maison = bloc_resultat("Modèle maison")

            gr.HTML(_partie("Bilan", "Les temps excluent le chargement du modèle. Un facteur temps "
                            "réel de 0,1 signifie dix fois plus vite que la parole."), padding=False)
            tableau = gr.Dataframe(headers=["Moteur", "État", "Transcription (s)",
                                            "Facteur temps réel", "WER"],
                                   show_label=False, interactive=False, wrap=True)
            rapport = gr.File(label="Rapport complet (.json)", interactive=False)

            gr.HTML(_partie("Le signal"), padding=False)
            figure = gr.Plot(show_label=False)

    entree.change(reference_exemple, inputs=[entree], outputs=[reference])
    moteur.change(changer_moteur, inputs=[moteur],
                  outputs=[langue, tache, modele, colonne_whisper, colonne_maison])
    bouton.click(lambda chemin: gr.update(visible=bool(chemin)), inputs=[entree],
                 outputs=[resultats]).then(
        traiter, inputs=[entree, moteur, modele, langue, tache, reference],
        outputs=[*sorties_whisper, *sorties_maison, tableau, rapport, figure],
        concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(theme=THEME_VOCALIS, css=CSS_VOCALIS)
