"""TESTS DE L'INDEXATION EN ARRIÈRE-PLAN ET DU FILTRE TEMPOREL (étape 12).

Lancement : uv run python tests/test_index_jobs.py

Les tests utilisent la collection de la BIBLIOTHÈQUE (et la suppriment à la fin)
pour ne jamais abîmer l'index du mode une vidéo.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import index_jobs
import library
import video_indexer

VIDEO = Path("data/videos/atelier.mp4")


def test_etat_et_eta():
    """Le temps restant suit une règle de trois et reste cohérent."""
    job = index_jobs.EtatJob(identifiant="test")
    assert job.reste() is None  # aucune progression : impossible d'estimer
    job.etat = "en_cours"
    job.fraction = 0.25
    job.demarre = time.time() - 20  # 20 s écoulées pour 25 %
    reste = job.reste()
    assert 55 < reste < 65, reste  # 20 * 0.75 / 0.25 = 60 s
    job.etat = "termine"
    assert job.reste() == 0.0
    instantane = job.instantane()
    assert set(instantane) >= {"etat", "fraction", "reste", "frames", "message"}
    print("1. état + estimation du temps restant ............... OK")


def test_garde_fou_video():
    """Impossible de changer de vidéo en arrière-plan sans le dire."""
    courante = video_indexer.video_courante()
    autre = Path("data/videos/atelier.mp4")
    if autre.resolve() == courante.resolve():
        print("2. garde-fou : vidéo courante = atelier.mp4 (test ignoré)")
        return
    try:
        index_jobs.demarrer(autre)
    except ValueError as e:
        assert "une vidéo" in str(e)
    else:
        raise AssertionError("le job aurait dû refuser de changer de vidéo")
    print("2. garde-fou : pas de changement de vidéo en tâche de fond OK")


def test_annulation():
    """On annule un job de bibliothèque et on vérifie qu'il s'arrête proprement."""
    if not VIDEO.exists():
        print("3. annulation : vidéo absente (ignoré)")
        return
    identifiant = index_jobs.demarrer(VIDEO, bibliotheque=True)
    # pendant l'indexation, le mode une vidéo doit rester lisible (pas de
    # mutation des variables globales de video_indexer)
    lues = video_indexer.nb_frames_indexees()
    for _ in range(300):
        etat = index_jobs.etat(identifiant)
        if etat["fraction"] >= 0.15 or etat["etat"] not in ("attente", "en_cours"):
            break
        time.sleep(0.1)
    index_jobs.annuler(identifiant)
    for _ in range(600):
        etat = index_jobs.etat(identifiant)
        if etat["etat"] not in ("attente", "en_cours"):
            break
        time.sleep(0.1)
    etat = index_jobs.etat(identifiant)
    assert etat["etat"] == "annule", etat
    assert "conserv" in etat["message"], etat["message"]
    assert video_indexer.nb_frames_indexees() == lues, "l'index simple a changé pendant le job"
    print(f"3. annulation : état « annule », index simple intact ({lues} frames) OK")

    library.supprimer_collection(VIDEO)  # ménage
    index_jobs.oublier(identifiant)


def test_filtre_temporel():
    """Le filtre `where` de Chroma restreint vraiment la plage temporelle."""
    from video_retriever import search_images

    tout = search_images("a technician inspecting a machine", 4)
    if not tout:
        print("4. filtre temporel : index vide (ignoré)")
        return
    borne = search_images(
        "a technician inspecting a machine", 4, filtre={"debut": 10.0, "fin": 20.0}
    )
    assert borne, "le filtre ne doit pas tout supprimer"
    assert all(10.0 <= r["timestamp"] <= 20.0 for r in borne), [r["timestamp"] for r in borne]
    print(f"4. filtre temporel : {[round(r['timestamp'], 1) for r in borne]} dans 10-20 s OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_etat_et_eta()
    test_garde_fou_video()
    test_annulation()
    test_filtre_temporel()
    print('{"etape": 12, "statut": "OK"}')
