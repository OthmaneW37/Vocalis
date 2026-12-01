"""Document éditable : chaque segment conserve ses bornes temporelles."""

from dataclasses import dataclass, replace

from stt.resultat import Resultat, vers_srt


@dataclass
class SegmentEditable:
    debut: float
    fin: float
    texte: str


class DocumentTranscription:
    def __init__(self, resultat: Resultat):
        segments = resultat.segments or ([(0.0, resultat.duree_audio, resultat.texte)]
                                          if resultat.texte else [])
        self.originaux = [SegmentEditable(float(d or 0), float(f if f is not None else resultat.duree_audio), t)
                          for d, f, t in segments]
        self.reinitialiser()

    def reinitialiser(self):
        self.segments = [replace(s) for s in self.originaux]

    def modifier(self, index: int, texte: str):
        self.segments[index].texte = texte

    @property
    def texte(self) -> str:
        return " ".join(s.texte.strip() for s in self.segments if s.texte.strip())

    def transformer(self, fonction):
        for s in self.segments:
            s.texte = fonction(s.texte)

    def srt(self) -> str:
        segments = [(s.debut, s.fin, s.texte.strip()) for s in self.segments if s.texte.strip()]
        return vers_srt(segments, max((s.fin for s in self.segments), default=0))
