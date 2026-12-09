"""INDEXATION : frames de la vidéo -> SigLIP2 -> Chroma.

Lancement : uv run python video_indexer.py

Version pour UNE seule vidéo à la fois : la vidéo courante (VIDEO_PATH par défaut).
changer_video() choisit une autre vidéo et vide l'index de la précédente.
"""
from pathlib import Path

import chromadb
import cv2
from langchain_chroma import Chroma
from PIL import Image

from siglip_utils import embed_images

# Configuration
ROOT = Path(__file__).resolve().parent  # dossier du projet
VIDEOS_DIR = ROOT / "data" / "videos"
VIDEO_PATH = VIDEOS_DIR / "maintenance.mp4"  # vidéo par défaut
VIDEO_COURANTE = ROOT / "data" / "video_courante.txt"  # mémorise la vidéo choisie
FRAMES_DIR = ROOT / "data" / "frames"
CHROMA_DIR = ROOT / "data" / "chroma_db"
COLLECTION = "video_frames"

INTERVALLE = 1.0  # une frame chaque seconde
MAX_SIDE = 640  # taille maximale des images enregistrées
BATCH_SIZE = 16  # nombre d'images encodées ensemble par SigLIP2
# Base Chroma persistante (via LangChain), distance cosinus.
# Pas de fonction d'embedding : les vecteurs sont calculés par SigLIP2.
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
base = Chroma(
    client=client,
    collection_name=COLLECTION,
    collection_configuration={"hnsw": {"space": "cosine"}},
)
# La fonction mmss(secondes) sert à convertir un temps exprimé en secondes en format
# minutes:secondes (MM:SS).
def mmss(secondes):
    """75.0 -> '01:15'"""
    return f"{int(secondes // 60):02d}:{int(secondes % 60):02d}"


def nb_frames_indexees():
    """Nombre de frames déjà dans la base (0 = vidéo pas encore indexée)."""
    return base._collection.count()


def _video_par_defaut():
    """Vidéo de repli quand data/video_courante.txt est vide ou pointe dans le vide.

    Ordre : VIDEO_PATH (maintenance.mp4) s'il existe, sinon la première vidéo
    trouvée dans data/videos/ (utile si la vidéo par défaut n'a jamais été
    téléversée), sinon VIDEO_PATH quand même (le message d'erreur viendra plus tard)."""
    if VIDEO_PATH.exists():
        return VIDEO_PATH
    videos = sorted(VIDEOS_DIR.glob("*"))
    if videos:
        return videos[0]
    return VIDEO_PATH


def video_courante():
    """La vidéo à indexer : la dernière choisie, sinon la vidéo par défaut.

    Tolère un fichier de mémoire vide, contenant des espaces, ou pointant vers
    un fichier supprimé/déplacé : on retombe alors sur la vidéo par défaut au
    lieu de renvoyer un chemin inexistant."""
    if VIDEO_COURANTE.exists():
        try:
            memorise = VIDEO_COURANTE.read_text(encoding="utf-8").strip()
        except OSError:  # fichier illisible (droits, disque...)
            memorise = ""
        if memorise and Path(memorise).exists():
            return Path(memorise)
    return _video_par_defaut()


def changer_video(chemin):
    """Choisit une nouvelle vidéo : vide la base et les frames de la précédente."""
    ids = base.get(include=[])["ids"]  # base._collection, attribut privé de LangChain
    if ids:
        base._collection.delete(ids=ids)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for image in FRAMES_DIR.glob("*.jpg"):
        image.unlink()
    # data/ peut ne pas exister (premier lancement sur une machine vierge)
    VIDEO_COURANTE.parent.mkdir(parents=True, exist_ok=True)
    VIDEO_COURANTE.write_text(str(Path(chemin).resolve()), encoding="utf-8")


def index_video(progression=None, *, plan=None, video=None, collection=None, dossier_frames=None):
    """Extrait une frame toutes les INTERVALLE secondes, l'encode avec SigLIP2
    et l'enregistre dans Chroma, par lots. Retourne le nombre de frames ajoutées.

    Les frames déjà indexées sont sautées : une indexation interrompue reprend.

    `plan` (optionnel, étape A4) : liste de timestamps à indexer À LA PLACE de la
    grille régulière — voir scene_detector.plan_indexation(). Par défaut None,
    donc une frame toutes les INTERVALLE secondes : comportement historique.
    En mode plan, une frame dont le timestamp est déjà couvert (à 0,4 s près)
    n'est pas redoublée.

    `video`, `collection`, `dossier_frames` (étape A8) : permettent d'indexer une
    AUTRE vidéo dans une AUTRE collection (bibliothèque multi-vidéos) sans
    toucher aux variables globales du module — donc sans risque en cas
    d'indexation en tâche de fond. Par défaut (None), on utilise la vidéo
    courante, la collection `video_frames` et `data/frames/` : comportement
    historique inchangé.
    """
    cible = collection if collection is not None else base  # base Chroma à remplir
    dossier = Path(dossier_frames) if dossier_frames is not None else FRAMES_DIR
    video = Path(video) if video is not None else video_courante()

    # Ouvrir la vidéo
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Impossible d'ouvrir la vidéo {video.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps > 0:  # FPS absent (0 ou NaN)
        fps = 25
    pas = max(1, round(fps * INTERVALLE))  # nombre de frames entre deux captures
    if plan:  # indexation adaptative : on capture exactement ces instants
        cibles = {round(float(t) * fps) for t in plan if float(t) >= 0}
        total = max(1, len(cibles))
        # Timestamps déjà présents : évite de doubler une frame proche
        existants = sorted(
            float(m["timestamp"])
            for m in cible.get(include=["metadatas"])["metadatas"]
            if "timestamp" in m
        )
    else:
        cibles = None
        existants = []
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // pas + 1)  # frames attendues

    dossier.mkdir(parents=True, exist_ok=True)
    deja_indexees = set(cible.get(include=[])["ids"])
    images, ids, documents, metadatas = [], [], [], []
    numero, frame_id, ajoutees = 0, 0, 0
    try:
        while cap.grab():  # avance d'une frame sans la décoder (rapide)
            # Grille régulière (comportement historique) OU instants du plan adaptatif
            if cibles is not None:
                capture = numero in cibles
            else:
                capture = numero % pas == 0
            if capture:
                timestamp = numero / fps
                nom_img = f"frame_{frame_id:04d}_{timestamp:06.1f}s.jpg"
                frame_id += 1

                if nom_img not in deja_indexees and not any(
                    abs(timestamp - t) < 0.4 for t in existants
                ):
                    ok, frame = cap.retrieve()  # décode seulement les frames gardées
                    if ok:
                        existants.append(timestamp)
                        # Conversion BGR (OpenCV) vers RGB, redimension, sauvegarde
                        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        img.thumbnail((MAX_SIDE, MAX_SIDE))
                        img.save(dossier / nom_img, quality=90)

                        images.append(img)
                        ids.append(nom_img)
                        documents.append(f"{video.name} - frame à {mmss(timestamp)}")
                        metadatas.append({"image": nom_img, "timestamp": timestamp})

                        # Lot plein : encoder avec SigLIP2 et enregistrer dans Chroma
                        if len(images) == BATCH_SIZE:
                            cible._collection.add(
                                ids=ids,
                                embeddings=embed_images(images),
                                documents=documents,
                                metadatas=metadatas,
                            )
                            ajoutees += len(images)
                            images, ids, documents, metadatas = [], [], [], []

                            if progression:
                                progression(
                                    min(frame_id / total, 0.99),
                                    f"Indexation... {frame_id}/{total} frames",
                                )
            numero += 1
    finally:
        # Toujours libérer le fichier vidéo, même si l'indexation échoue
        # ou si une exception (Ctrl-C, erreur disque) interrompt la boucle.
        cap.release()
    # Dernier lot (incomplet)
    if images:
        cible._collection.add(
            ids=ids,
            embeddings=embed_images(images),
            documents=documents,
            metadatas=metadatas,
        )
        ajoutees += len(images)

    if frame_id == 0:
        raise ValueError(f"Aucune frame lue dans {video.name}")

    if progression:
        progression(1.0,f"{frame_id} frames indexées")
    return ajoutees
if __name__ == "__main__":
    n = index_video(progression=lambda f, m: print(f"\r[{f:4.0%}] {m}", end=""))
    print(f"\n{n} nouvelle(s) frame(s) indexée(s)")