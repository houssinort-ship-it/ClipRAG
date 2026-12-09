"""WHISPER ClipRAG — extraire l'audio d'une vidéo et le transcrire en texte daté.

Deux étapes bien séparées :

1. `lire_audio(source)` : PyAV décode la piste audio et la rééchantillonne en
   **mono 16 kHz float32** — exactement ce qu'attend Whisper. `source` peut être
   un chemin de fichier (vidéo ou audio) ou des octets (`st.audio_input`).
2. `transcrire(audio)` : Whisper (transformers) transcrit par **fenêtres de 30 s**
   et renvoie des segments datés [{debut, fin, texte}]. Les 30 s sont la taille
   native du contexte de Whisper : au-delà, il faudrait découper ailleurs.

Modèle : `openai/whisper-tiny` par défaut (~75 Mo, rapide, suffisant pour une
démo) ; passer `CLIPRAG_WHISPER_MODEL=openai/whisper-small` pour plus de justesse.
Tout tourne sur CPU.

Lancement : uv run python whisper_utils.py [chemin_video]
"""
from __future__ import annotations

import io
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ECHANTILLONNAGE = 16000  # Hz : imposé par Whisper
FENETRE = 30.0  # secondes : contexte natif de Whisper
MODELE_DEFAUT = os.environ.get("CLIPRAG_WHISPER_MODEL", "openai/whisper-tiny")
# Marqueurs de temps produits par decode_with_timestamps : <|12.34|>
MOTIF_TEMPS = re.compile(r"<\|(\d+(?:\.\d+)?)\|>")


def modele_whisper() -> str:
    """Nom du modèle Whisper utilisé (surchargeable par CLIPRAG_WHISPER_MODEL)."""
    return os.environ.get("CLIPRAG_WHISPER_MODEL", MODELE_DEFAUT)


@lru_cache(maxsize=1)  # chargé une seule fois par processus
def load_whisper(modele: str | None = None):
    """Retourne (processeur, modèle) prêts pour l'inférence (CPU, float32)."""
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    nom = modele or modele_whisper()
    processeur = AutoProcessor.from_pretrained(nom)
    modele_charge = WhisperForConditionalGeneration.from_pretrained(nom)
    modele_charge.eval()
    return processeur, modele_charge


def lire_audio(source, echantillonnage: int = ECHANTILLONNAGE) -> np.ndarray:
    """Chemin ou octets -> signal mono float32 à `echantillonnage` Hz.

    Lève ValueError avec un message clair si le fichier n'a pas de piste audio.
    """
    import av

    flux_entree = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    morceaux: list[np.ndarray] = []
    with av.open(flux_entree) as conteneur:
        if not conteneur.streams.audio:
            raise ValueError("Aucune piste audio dans ce fichier")
        decodeur = conteneur.streams.audio[0]
        # Rééchantillonneur PyAV : sortie fltp (float 32 bits planaire) mono
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=echantillonnage)
        for trame in conteneur.decode(decodeur):
            for convertie in resampler.resample(trame):
                morceaux.append(convertie.to_ndarray())
        for convertie in resampler.resample(None):  # vidage du tampon interne
            morceaux.append(convertie.to_ndarray())

    if not morceaux:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(morceaux, axis=-1).reshape(-1).astype(np.float32)


def _segments_depuis_marqueurs(brut: str, decalage: float = 0.0) -> list[dict]:
    """Découpe « <|0.00|> bonjour <|1.80|> suite » en segments datés.

    Les marqueurs encadrent chaque groupe de mots : le texte entre deux marqueurs
    appartient à l'intervalle [temps du marqueur avant, temps du marqueur suivant].
    """
    marqueurs = [(m.start(), m.end(), float(m.group(1))) for m in MOTIF_TEMPS.finditer(brut)]
    segments: list[dict] = []
    for index, (_, fin_marque, debut) in enumerate(marqueurs):
        fin_texte = marqueurs[index + 1][0] if index + 1 < len(marqueurs) else len(brut)
        texte = brut[fin_marque:fin_texte].strip()
        if not texte or texte in {".", "-", "..."}:
            continue
        fin = marqueurs[index + 1][2] if index + 1 < len(marqueurs) else debut
        # On ne garde que les formes utiles à la recherche (lettres/chiffres)
        if not re.search(r"\w", texte):
            continue
        segments.append(
            {
                "debut": round(debut + decalage, 2),
                "fin": round(max(fin, debut) + decalage, 2),
                "texte": re.sub(r"\s+", " ", texte),
            }
        )
    return segments


def transcrire(
    audio: np.ndarray,
    langue: str | None = None,
    fenetre: float = FENETRE,
    modele: str | None = None,
) -> list[dict]:
    """Signal 16 kHz -> segments [{debut, fin, texte}] (secondes, absolues).

    `langue` : code ISO (« fr », « ar ») ou None pour la détection automatique.
    `fenetre` : taille des tranches envoyées à Whisper (30 s = son contexte natif).
    """
    import torch

    if audio is None or len(audio) == 0:
        return []
    processeur, modele_charge = load_whisper(modele)
    taille = max(1, int(fenetre * ECHANTILLONNAGE))
    segments: list[dict] = []

    for depart in range(0, len(audio), taille):
        tranche = audio[depart : depart + taille]
        if len(tranche) < ECHANTILLONNAGE // 2:  # moins de 0,5 s : inutile
            continue
        caracteristiques = processeur(
            tranche, sampling_rate=ECHANTILLONNAGE, return_tensors="pt"
        ).input_features
        options = {"return_timestamps": True}
        if langue:  # sinon Whisper détecte la langue du passage
            options["language"] = langue
        with torch.inference_mode():
            identifiants = modele_charge.generate(caracteristiques, **options)
        # decode_with_timestamps : le texte revient avec ses marqueurs <|t.t|>
        brut = processeur.batch_decode(
            identifiants, skip_special_tokens=False, decode_with_timestamps=True
        )[0]
        segments.extend(_segments_depuis_marqueurs(brut, decalage=depart / ECHANTILLONNAGE))
    return segments


def transcrire_fichier(
    source, langue: str | None = None, fenetre: float = FENETRE, modele: str | None = None
) -> list[dict]:
    """Raccourci : fichier (ou octets) -> segments datés."""
    return transcrire(lire_audio(source), langue=langue, fenetre=fenetre, modele=modele)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from video_indexer import mmss, video_courante

    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else video_courante()
    print(f"Fichier : {chemin.name} (modèle {modele_whisper()})")
    try:
        audio = lire_audio(chemin)
    except ValueError as e:
        raise SystemExit(f"Impossible de lire l'audio : {e}")
    print(f"Audio : {len(audio) / ECHANTILLONNAGE:.1f} s, {len(audio)} échantillons, {audio.dtype}")

    segments = transcrire(audio, langue=None)
    print(f"{len(segments)} segment(s) transcrit(s) :\n")
    for s in segments:
        print(f"  [{mmss(s['debut'])} → {mmss(s['fin'])}] {s['texte']}")
    if not segments:
        print("  (aucune parole détectée : essayez un autre fichier ou un modèle plus grand)")
