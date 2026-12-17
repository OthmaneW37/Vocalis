# Identité visuelle — Vocalis

Charte graphique de référence pour harmoniser la présentation de soutenance et les interfaces de Vocalis (application Windows PySide6 et démo Gradio).

## 1. Direction artistique

**« Studio Audio / Éditorial Suisse »** *(inspiration appareils audio Dieter Rams / Teenage Engineering et instruments de mesure acoustique)*.

L’objectif est d’éviter l’esthétique générique sombre + néon au profit d’une identité sobre, chaleureuse et technique : un contraste franc entre **papier technique crème**, **encre noire mate**, **typographie monospace** pour les mesures audio et **un seul accent orange signal**.

---

## 2. Palette de couleurs

### Mode clair — Fenêtre principale & onglets

| Rôle | Nom | Code Hex |
|---|---|---|
| Fond principal (papier technique) | Crème chaud | `#F4F1EA` |
| Surface secondaire / bandeaux / champs | Papier dense | `#EAE5DA` |
| Bordures / filets principaux | Sable gris | `#DDD7CA` |
| Grille subtile / séparateurs secondaires | Beige fin | `#E6E1D6` |
| Texte principal / titres / filets forts | Noir mat | `#141413` |
| Texte secondaire / descriptions | Gris pierre | `#57534E` |
| Annotations / placeholders / labels | Gris chaud | `#8C857B` |

### Couleur d’accent unique — Signal audio

| Rôle | Nom | Code Hex |
|---|---|---|
| Accent principal (écoute active, onglet actif, bouton clé, témoin `● REC`) | Orange signal | `#EA580C` |
| Survol (hover) | Orange profond | `#C2410C` |
| État pressé / accent foncé | Terre brûlée | `#9A3412` |
| Fond léger de mise en avant / sélection douce | Orange papier | `#FDECE2` |

### Mode sombre — Pastille flottante, état `● REC` & rack audio

| Rôle | Nom | Code Hex |
|---|---|---|
| Fond principal | Charbon mat | `#141413` |
| Panneau secondaire | Charbon doux | `#22211F` |
| Bordures / filets | Gris anthracite | `#3A3834` |
| Texte principal | Blanc pur | `#FFFFFF` |
| Texte secondaire | Pierre clair | `#D6D3D1` / `#A8A29E` |

### Dégradé spectrogramme & niveaux audio *(du silence aux pics)*

```text
#1C1917 → #292524 → #57534E → #9A3412 → #C2410C → #EA580C → #FB923C → #FDE68A
```

---

## 3. Typographie (polices natives Windows)

- **Interface, titres et texte dicté** : `Segoe UI`
  - Titres en **Bold**, texte courant en **Regular**, contraste fort sur `#F4F1EA` ou `#141413`.
- **Données techniques et audio** : `Consolas` *(monospace)*
  - Raccourcis (`CTRL+SPACE`), paramètres audio (`16 KHZ · MONO`, `80 HZ`), durées, horaires `.srt`, statuts (`REC`, `PRÊT`, `HORS LIGNE`) et métriques (`WER`, `CER`, `RTF`).

---

## 4. Règles de forme et de mise en page

- **Règle 90 / 10** : 90 % de tons neutres chauds (`#F4F1EA`, `#141413`, `#57534E`), 10 % d’orange signal (`#EA580C`) réservé à l’action active et au signal vocal.
- **Filets fins plutôt que cartes lourdes** : privilégier des séparateurs nets de `1 px` (`#DDD7CA` ou `#141413`) plutôt que des ombres portées, de gros dégradés ou des cartes empilées.
- **Coins nets ou très discrets** : rayon de `2 px` à `4 px` maximum sur les boutons, champs et panneaux ; **cercle plein** réservé au témoin d’écoute / enregistrement (`●`).
- **Motifs authentiques** : privilégier de vraies formes d’ondes et de vrais spectrogrammes issus des signaux audio de Vocalis.

---

## 5. Application sur la plateforme Vocalis

- **Fenêtre principale (`vocalis/ui/style.py`)** :
  - Fond `#F4F1EA`, texte `#141413`, descriptions `#57534E`.
  - Onglets épurés avec indicateur actif `#EA580C`.
  - Bouton principal `#141413` texte `#FFFFFF` (hover `#22211F`), ou `#EA580C` pour le démarrage de dictée.
  - Champs de saisie sur `#FFFFFF` ou `#EAE5DA` avec bordure `1 px #DDD7CA` et focus `#EA580C`.
- **Pastille flottante (`vocalis/ui/pastille.py`)** :
  - Fond `#141413`, bordure `1 px #3A3834`, témoin rond `#EA580C` pendant l’écoute.
  - Barres de niveau micro en `#F4F1EA` (niveau normal) et `#EA580C` (pics vocaux).
- **Horodatages, historique & démo Gradio (`app.py`)** :
  - Horaires `.srt`, durées, noms de moteurs et taux WER/CER en `Consolas` (`#57534E` / `#EA580C`).
