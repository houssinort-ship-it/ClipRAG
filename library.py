"""BIBLIOTHÈQUE MULTI-VIDÉOS ClipRAG — une collection Chroma par vidéo.

Le mode historique reste le défaut : UNE vidéo dans la collection `video_frames`.
Ici, on ajoute un mode « bibliothèque » qui range chaque vidéo dans sa propre
collection `video_<empreinte>` (empreinte = 8 caractères du SHA-1 du chemin
absolu). Deux vidéos ne se mélangent donc jamais.

Trois précautions indispensables :
1. Les frames sont enregistrées dans `data/frames/<empreinte>/` — sinon deux
   vidéos écriraient les mêmes noms de fichiers (frame_0000_…) et la première
   perdrait ses images.
2. On réutilise `index_video()` en lui passant explicitement la collection, le
   dossier de frames et la vidéo (`index_video(..., video=, collection=,
   dossier_frames=)`). Aucune variable globale n'est modifiée : c'est donc
   compatible avec une indexation en tâche de fond (index_jobs.py).
3. `choisir_video()` n'EFFACE rien : elle écrit seulement `data/video_courante.txt`.
   (Pour repartir de zéro en mode une vidéo, `changer_video()` continue de vider
   `video_frames`.)

Lancement :
    uv run python library.py --list
    uv run python library.py --index data/videos/whisper.mp4
    uv run python library.py --query "spectrogramme"
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
from langchain_chroma import Chroma

from video_indexer import CHROMA_DIR, INTERVALLE, VIDEO_COURANTE, VIDEOS_DIR, mmss

ROOT = Path(__file__).resolve().parent
PREFIXE = "video_"
COLLECTION_DEFAUT = "video_frames"  # collection du mode « une vidéo » (inchangée)
FRAMES_ROOT = ROOT / "data" / "frames"
FLAG_MULTI = ROOT / "data" / "mode_multi.txt"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))


# --------------------------------------------------------------------------- #
# Empreinte, collection et dossier de frames d'une vidéo
# --------------------------------------------------------------------------- #
def empreinte(chemin: str | Path) -> str:
    """8 caractères stables pour une vidéo (SHA-1 de son chemin absolu)."""
    absolu = str(Path(chemin).resolve()).lower().encode("utf-8")
    return hashlib.sha1(absolu).hexdigest()[:8]


def nom_collection(chemin: str | Path) -> str:
    """Nom de la collection Chroma dédiée : video_<empreinte>."""
    return f"{PREFIXE}{empreinte(chemin)}"


def dossier_frames(chemin: str | Path) -> Path:
    """Dossier d'images de CETTE vidéo (data/frames/<empreinte>)."""
    return FRAMES_ROOT / empreinte(chemin)


@lru_cache(maxsize=32)
def collection(chemin: str | Path) -> Chroma:
    """Ouvre (ou crée) la collection dédiée d'une vidéo, distance cosinus."""
    return Chroma(
        client=client,
        collection_name=nom_collection(chemin),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def nb_frames(chemin: str | Path) -> int:
    """Nombre de frames indexées pour cette vidéo (0 = pas indexée)."""
    return collection(chemin)._collection.count()  # attribut privé de LangChain


# --------------------------------------------------------------------------- #
# État du mode bibliothèque (persisté dans un petit fichier)
# --------------------------------------------------------------------------- #
def est_actif() -> bool:
    """Le mode bibliothèque est-il activé ?"""
    return FLAG_MULTI.exists() and FLAG_MULTI.read_text(encoding="utf-8").strip() == "1"


def activer(actif: bool = True) -> bool:
    """Active ou désactive le mode bibliothèque."""
    FLAG_MULTI.parent.mkdir(parents=True, exist_ok=True)
    FLAG_MULTI.write_text("1" if actif else "0", encoding="utf-8")
    return actif


# --------------------------------------------------------------------------- #
# Inventaire
# --------------------------------------------------------------------------- #
def videos_disponibles() -> list[Path]:
    """Toutes les vidéos présentes dans data/videos/."""
    if not VIDEOS_DIR.exists():
        return []
    return sorted(p for p in VIDEOS_DIR.iterdir() if p.is_file())


def videos_indexees() -> list[dict]:
    """[{chemin, nom, collection, frames, dossier}] pour les vidéos déjà indexées."""
    inventaire = []
    for chemin in videos_disponibles():
        frames = nb_frames(chemin)
        if frames:  # on ne garde que celles qui ont du contenu
            inventaire.append(
                {
                    "chemin": chemin,
                    "nom": chemin.name,
                    "collection": nom_collection(chemin),
                    "frames": frames,
                    "dossier": dossier_frames(chemin),
                }
            )
    return inventaire


def choisir_video(chemin: str | Path) -> None:
    """Désigne la vidéo courante SANS rien effacer (contrairement à changer_video)."""
    VIDEO_COURANTE.parent.mkdir(parents=True, exist_ok=True)
    VIDEO_COURANTE.write_text(str(Path(chemin).resolve()), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Indexation dans la collection de la vidéo
# --------------------------------------------------------------------------- #
def indexer_dans_collection(
    chemin: str | Path, progression=None, plan: list[float] | None = None
) -> int:
    """Indexe une vidéo dans SA collection. Renvoie le nombre de frames ajoutées.

    Astuce assumée : on prête temporairement à `video_indexer` la collection,
    le dossier de frames et le fichier de mémoire de cette vidéo, puis on
    restaure tout dans `finally`. Ainsi la boucle d'indexation (reprise,
    grab/retrieve, lots de BATCH_SIZE, try/finally sur cap.release) n'existe
    qu'à un seul endroit du projet.
    """
    import video_indexer as vi

    chemin = Path(chemin)
    if not chemin.exists():
        raise ValueError(f"Vidéo introuvable : {chemin}")
    dossier = dossier_frames(chemin)
    dossier.mkdir(parents=True, exist_ok=True)
    # On passe explicitement la collection et le dossier : aucune variable
    # globale n'est modifiée, donc c'est sûr même en tâche de fond.
    return vi.index_video(
        progression=progression,
        plan=plan,
        video=chemin,
        collection=collection(chemin),
        dossier_frames=dossier,
    )


# --------------------------------------------------------------------------- #
# Recherche transversale
# --------------------------------------------------------------------------- #
def rechercher_videos(
    question: str, n_results: int = 5, par_video: int = 3, filtre: dict | None = None
) -> list[dict]:
    """Cherche la question dans TOUTES les collections indexées.

    Renvoie une liste de groupes : [{video, chemin, frames: [...], meilleur}],
    classés par meilleure similarité. `n_results` limite le nombre de groupes
    renvoyés ; `par_video` limite les frames montrées dans chaque groupe.
    """
    from siglip_utils import embed_text

    question = (question or "").strip()
    if not question:
        return []

    vecteur = embed_text(question)  # un seul encodage pour toutes les vidéos
    groupes: list[dict] = []
    for info in videos_indexees():
        col = collection(info["chemin"])
        total = info["frames"]
        where = None
        if filtre:  # même convention que video_retriever : {debut, fin}
            where = {
                "$and": [
                    {"timestamp": {"$gte": float(filtre["debut"])}},
                    {"timestamp": {"$lte": float(filtre["fin"])}},
                ]
            }
        trouves = col.similarity_search_by_vector_with_relevance_scores(
            vecteur, k=min(par_video, total), filter=where
        )
        frames = [
            dict(
                document.metadata,
                chemin=str(info["dossier"] / document.metadata["image"]),
                distance=float(distance),
                video=info["nom"],
            )
            for document, distance in trouves
        ]
        if not frames:
            continue
        groupes.append(
            {
                "video": info["nom"],
                "chemin": info["chemin"],
                "frames": frames,
                "meilleur": min(f["distance"] for f in frames),
                "score": 1.0 - min(f["distance"] for f in frames),
            }
        )
    groupes.sort(key=lambda g: g["meilleur"])
    return groupes[:n_results]


def supprimer_collection(chemin: str | Path) -> int:
    """Supprime la collection d'une vidéo et ses images. Renvoie le nombre de frames retirées."""
    frames = nb_frames(chemin)
    try:
        client.delete_collection(nom_collection(chemin))
    except Exception:  # collection absente : rien à faire
        pass
    collection.cache_clear()  # l'objet en cache pointe sur une collection supprimée
    dossier = dossier_frames(chemin)
    if dossier.exists():
        for image in dossier.glob("*.jpg"):
            image.unlink()
    return frames


def _cli() -> int:
    analyseur = argparse.ArgumentParser(description="Bibliothèque multi-vidéos ClipRAG")
    analyseur.add_argument("--list", action="store_true", help="liste les vidéos indexées")
    analyseur.add_argument("--index", metavar="VIDEO", help="indexe une vidéo dans sa collection")
    analyseur.add_argument("--query", metavar="TEXTE", help="cherche dans toutes les vidéos")
    analyseur.add_argument("--on", action="store_true", help="active le mode bibliothèque")
    analyseur.add_argument("--off", action="store_true", help="revient au mode une vidéo")
    arguments = analyseur.parse_args()

    if arguments.on or arguments.off:
        etat = activer(bool(arguments.on))
        print(f"Mode bibliothèque : {'activé' if etat else 'désactivé'}")

    if arguments.index:
        chemin = Path(arguments.index)
        try:
            ajoutees = indexer_dans_collection(
                chemin, progression=lambda f, m: print(f"\r  [{f:4.0%}] {m}", end="")
            )
        except ValueError as e:
            print(f"\nERREUR : {e}")
            return 1
        print(f"\n{ajoutees} frame(s) ajoutée(s) — total {nb_frames(chemin)} pour {chemin.name}")
        print(f"collection : {nom_collection(chemin)} | frames : {dossier_frames(chemin)}")

    if arguments.query:
        groupes = rechercher_videos(arguments.query, n_results=5, par_video=3)
        print(f'\nRecherche transversale : « {arguments.query} » -> {len(groupes)} vidéo(s)')
        for groupe in groupes:
            print(f"  🎬 {groupe['video']} (cos {groupe['score']:.3f})")
            for frame in groupe["frames"]:
                print(
                    f"     {mmss(frame['timestamp'])}  cos {1 - frame['distance']:.3f}  "
                    f"{frame['image']}"
                )

    if not any(vars(arguments).values()):
        inventaire = videos_indexees()
        print(f"{len(inventaire)} vidéo(s) indexée(s) sur {len(videos_disponibles())} disponibles :")
        for info in inventaire:
            print(
                f"  {info['nom']:<22} {info['frames']:>4} frames  "
                f"collection {info['collection']}  1 frame/{INTERVALLE} s"
            )
        if not inventaire:
            print("  (aucune : uv run python library.py --index data/videos/<fichier>.mp4)")
        print(f"\nMode bibliothèque : {'activé' if est_actif() else 'désactivé'}")
        print(f"Collection du mode une vidéo (inchangée) : {COLLECTION_DEFAUT}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(_cli())
