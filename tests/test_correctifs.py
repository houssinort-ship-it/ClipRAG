"""TESTS DES CORRECTIFS (étape 1) — sans toucher à l'index réel.

Lancement : uv run python tests/test_correctifs.py

Trois vérifications :
1. video_courante() tolère un fichier de mémoire vide / un chemin disparu ;
2. index_video() reprend après interruption (aucune frame ajoutée deux fois) ;
3. index_video() libère la vidéo même quand l'indexation échoue (try/finally) :
   sur Windows, un handle resté ouvert empêche de renommer le fichier.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

# Le module est dans le dossier parent : on l'ajoute au chemin d'importation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import video_indexer as vi  # noqa: E402


class FauxBase:
    """Imite l'objet Chroma de LangChain et échoue exprès sur l'ajout."""

    def __init__(self):
        self.ajouts = 0

        class _Col:
            def add(inner, **kwargs):  # noqa: N805
                raise RuntimeError("panne simulée du disque")

        self._collection = _Col()

    def get(self, include=None):
        return {"ids": []}  # rien n'est encore indexé


def test_video_courante_robuste(tmp: Path):
    memoire = tmp / "video_courante.txt"
    vraie_memoire = vi.VIDEO_COURANTE
    vi.VIDEO_COURANTE = memoire
    try:
        # 1. fichier absent
        assert vi.video_courante().name == vi._video_par_defaut().name, "absent KO"
        # 2. fichier vide
        memoire.write_text("   \n", encoding="utf-8")
        assert vi.video_courante().name == vi._video_par_defaut().name, "vide KO"
        # 3. chemin qui n'existe plus
        memoire.write_text(str(tmp / "disparue.mp4"), encoding="utf-8")
        assert vi.video_courante().name == vi._video_par_defaut().name, "disparu KO"
        # 4. chemin valide : c'est bien lui qui est renvoyé
        memoire.write_text(str(tmp / "ok.mp4"), encoding="utf-8")
        (tmp / "ok.mp4").write_bytes(b"")
        assert vi.video_courante().name == "ok.mp4", "valide KO"
    finally:
        vi.VIDEO_COURANTE = vraie_memoire
    print("1. video_courante() robuste ................. OK")


def test_reprise():
    avant = vi.nb_frames_indexees()
    ajoutees = vi.index_video()  # tout est déjà indexé : doit valoir 0
    apres = vi.nb_frames_indexees()
    assert ajoutees == 0, f"reprise KO : {ajoutees} frame(s) ajoutée(s) en double"
    assert avant == apres, f"reprise KO : la base est passée de {avant} à {apres}"
    print(f"2. reprise après interruption .............. OK ({apres} frames, 0 ajout)")


def test_liberation_video(tmp: Path):
    """Indexation sur une fausse base qui plante : le fichier doit être libéré."""
    video = vi.VIDEO_PATH
    vrais = (vi.base, vi.FRAMES_DIR, vi.VIDEO_COURANTE)
    vi.base = FauxBase()
    vi.FRAMES_DIR = tmp / "frames"
    vi.VIDEO_COURANTE = tmp / "video_courante.txt"
    vi.VIDEO_COURANTE.write_text(str(video), encoding="utf-8")
    try:
        try:
            vi.index_video()
        except RuntimeError as e:
            assert "panne simulée" in str(e), "mauvaise erreur propagée"
        # Si cap.release() manquait, Windows refuserait ce rename.
        os.rename(video, video.with_suffix(".tmp"))
        os.rename(video.with_suffix(".tmp"), video)
    finally:
        vi.base, vi.FRAMES_DIR, vi.VIDEO_COURANTE = vrais
    print("3. cap.release() sur le chemin d'erreur ...... OK (fichier non verrouillé)")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_video_courante_robuste(tmp)
        test_reprise()
        test_liberation_video(tmp)
    print(json.dumps({"etape": 1, "statut": "OK"}, ensure_ascii=False))
