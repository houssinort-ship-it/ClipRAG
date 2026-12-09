"""TESTS DES PAROLES (étape 9) — extraction audio, analyse des marqueurs, recherche.

Lancement : uv run python tests/test_paroles.py

On évite volontairement la transcription (lente, elle télécharge un modèle) :
on teste ce qui décide de la justesse — la conversion audio et le découpage
des marqueurs de temps de Whisper.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import whisper_utils
from transcript_indexer import chercher_paroles, nb_segments_indexes, _en_cache, modele_texte

VIDEO_SON = Path("data/videos/whisper.mp4")


def test_extraction_audio():
    audio = whisper_utils.lire_audio(VIDEO_SON)
    assert audio.dtype.name == "float32", audio.dtype
    assert audio.ndim == 1, audio.shape  # mono
    duree = len(audio) / whisper_utils.ECHANTILLONNAGE
    assert 25 < duree < 35, duree
    assert abs(float(audio.max()) - 1.0) < 1.0 and float(audio.max()) > 0.01
    print(f"1. audio : {duree:.1f} s mono 16 kHz float32 ......... OK")


def test_marqueurs_whisper():
    """Le format « <|0.00|> texte <|3.44|> suite » doit donner des segments datés."""
    brut = "<|0.00|> Bonjour à tous.<|3.44|><|3.44|> Voici Whisper.<|7.10|>"
    segments = whisper_utils._segments_depuis_marqueurs(brut, decalage=10.0)
    assert len(segments) == 2, segments
    assert segments[0]["debut"] == 10.0 and segments[0]["fin"] == 13.44
    assert segments[0]["texte"] == "Bonjour à tous."
    assert segments[1]["debut"] == 13.44 and segments[1]["texte"] == "Voici Whisper."
    # un marqueur sans texte ne crée pas de segment vide
    assert whisper_utils._segments_depuis_marqueurs("<|0.00|><|1.00|>") == []
    print("2. marqueurs : découpage, décalage, vides ignorés ..... OK")


def test_modele_texte():
    nom = modele_texte()
    assert "MiniLM" in nom, nom
    print(f"3. modèle texte : {nom.split('/')[-1]} (en cache : {_en_cache(nom)}) OK")


def test_recherche_paroles():
    total = nb_segments_indexes()
    if total == 0:
        print("4. recherche : aucun segment indexé (ignoré)")
        return
    from video_indexer import video_courante

    trouves = chercher_paroles("spectrogramme", 3)
    if video_courante().name != "whisper.mp4":
        # L'index a été construit sur whisper.mp4 : pour une autre vidéo, la
        # recherche doit renvoyer VIDE (aucun mélange de vidéos).
        assert trouves == [], "les vidéos se mélangent"
        print(f"4. recherche : {total} segments, filtre par vidéo OK")
        return
    assert trouves, "au moins un segment attendu"
    premier = trouves[0]
    for cle in ("timestamp", "debut", "fin", "texte", "image", "chemin", "distance"):
        assert cle in premier, cle
    assert premier["distance"] >= 0.0
    assert premier["fin"] >= premier["debut"]
    print(f"4. recherche : {len(trouves)} segment(s), top = {premier['texte'][:40]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_extraction_audio()
    test_marqueurs_whisper()
    test_modele_texte()
    test_recherche_paroles()
    print('{"etape": 9, "statut": "OK"}')
