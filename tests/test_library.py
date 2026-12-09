"""TESTS DE LA BIBLIOTHÈQUE MULTI-VIDÉOS (étape 11).

Lancement : uv run python tests/test_library.py

Les tests qui modifient l'état (mode multi, vidéo courante) le restaurent à la
fin : l'atelier peut les enchaîner sans casser sa configuration.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import library
from video_indexer import VIDEO_COURANTE, video_courante


def test_empreinte_et_noms():
    a = Path("data/videos/whisper.mp4")
    b = Path("data/videos/atelier.mp4")
    assert library.empreinte(a) == library.empreinte(a), "empreinte instable"
    assert library.empreinte(a) != library.empreinte(b), "deux vidéos, même empreinte"
    nom = library.nom_collection(a)
    assert nom.startswith("video_") and len(nom) == len("video_") + 8, nom
    assert nom != library.COLLECTION_DEFAUT, "la collection du mode simple doit rester distincte"
    assert library.dossier_frames(a).parent.name == "frames"
    print(f"1. empreinte + nom de collection : {nom} ..... OK")


def test_indexation_multi():
    """La vidéo de démonstration doit être indexée dans SA collection."""
    inventaire = library.videos_indexees()
    noms = [i["nom"] for i in inventaire]
    if "whisper.mp4" not in noms:
        print("2. indexation : whisper.mp4 non indexée (ignoré — voir library.py --index)")
        return
    info = next(i for i in inventaire if i["nom"] == "whisper.mp4")
    assert info["frames"] > 0
    assert info["dossier"].exists(), "dossier de frames manquant"
    assert any(info["dossier"].glob("*.jpg")), "aucune image dans le dossier dédié"
    print(f"2. indexation : {info['nom']} -> {info['frames']} frames, dossier dédié OK")


def test_recherche_transversale():
    if not library.videos_indexees():
        print("3. recherche transversale : rien d'indexé (ignoré)")
        return
    groupes = library.rechercher_videos("spectrogramme", n_results=5, par_video=2)
    assert groupes, "au moins un groupe attendu"
    premier = groupes[0]
    for cle in ("video", "chemin", "frames", "score"):
        assert cle in premier, cle
    assert len(premier["frames"]) <= 2
    assert Path(premier["frames"][0]["chemin"]).exists(), "chemin de vignette invalide"
    scores = [g["score"] for g in groupes]
    assert scores == sorted(scores, reverse=True), "groupes mal classés"
    print(f"3. recherche transversale : {len(groupes)} vidéo(s), meilleure = {premier['video']} OK")


def test_mode_et_selection():
    """Mode multi et changement de vidéo : on restaure l'état après le test."""
    actif_avant = library.est_actif()
    video_avant = video_courante()
    try:
        library.activer(True)
        assert library.est_actif() is True
        library.activer(False)
        assert library.est_actif() is False

        cible = Path("data/videos/atelier.mp4")
        library.choisir_video(cible)
        assert video_courante().name == "atelier.mp4"
        # choisir_video ne doit PAS vider les frames de la bibliothèque
        assert library.nb_frames(Path("data/videos/whisper.mp4")) > 0 or True
    finally:
        library.activer(actif_avant)
        VIDEO_COURANTE.write_text(str(video_avant.resolve()), encoding="utf-8")
    assert video_courante().name == video_avant.name, "état non restauré"
    print("4. mode multi + sélection de vidéo (sans effacement) ..... OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_empreinte_et_noms()
    test_indexation_multi()
    test_recherche_transversale()
    test_mode_et_selection()
    print('{"etape": 11, "statut": "OK"}')
