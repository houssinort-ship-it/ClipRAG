"""INDEX DES PAROLES ClipRAG — chercher ce qui est DIT, pas seulement ce qui est vu.

Pipeline :
    vidéo --PyAV--> audio 16 kHz --Whisper--> segments datés
          --transformers (pooling moyen)--> vecteurs --Chroma--> collection "video_transcript"

Deux collections coexistent donc :
    video_frames     : les images (SigLIP2, 768 dim)      -> « on voit »
    video_transcript : les paroles (MiniLM, 384 dim)      -> « on entend »

Le modèle de texte est choisi selon ce qui est DÉJÀ en cache sur la machine :
multilingue si présent (utile en français/arabe), sinon `all-MiniLM-L6-v2`
(90 Mo, anglais). Forcer avec CLIPRAG_TEXT_MODEL=... et relancer l'indexation.

Aucune dépendance ajoutée : transformers + torch sont déjà là (pas de
sentence-transformers), et on fait le pooling moyen à la main.

Lancement :
    uv run python transcript_indexer.py
    uv run python transcript_indexer.py data/videos/whisper.mp4
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
from langchain_chroma import Chroma

from video_indexer import CHROMA_DIR, FRAMES_DIR, base as base_frames, mmss, video_courante

ROOT = Path(__file__).resolve().parent
COLLECTION = "video_transcript"  # nom imposé par l'atelier
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
TAILLE_LOT = 32
BATCH_SIZE = 32

MULTILINGUE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LEGER = "sentence-transformers/all-MiniLM-L6-v2"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
base_paroles = Chroma(
    client=client,
    collection_name=COLLECTION,
    collection_configuration={"hnsw": {"space": "cosine"}},
)


# --------------------------------------------------------------------------- #
# Modèle d'embedding texte (transformers seul, sans sentence-transformers)
# --------------------------------------------------------------------------- #
def _en_cache(nom: str) -> bool:
    """Le modèle est-il déjà téléchargé dans le cache Hugging Face ?"""
    dossier = Path.home() / ".cache" / "huggingface" / "hub"
    return (dossier / f"models--{nom.replace('/', '--')}").exists()


def modele_texte() -> str:
    """Modèle d'embedding retenu : CLIPRAG_TEXT_MODEL, sinon le plus économe utile."""
    force = os.environ.get("CLIPRAG_TEXT_MODEL")
    if force:
        return force
    for candidat in (MULTILINGUE, LEGER):  # multilingue seulement s'il est déjà là
        if _en_cache(candidat):
            return candidat
    return LEGER


@lru_cache(maxsize=1)
def _charger_modele_texte(nom: str):
    """(tokenizer, modèle) Hugging Face — chargés une seule fois."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(nom)
    modele = AutoModel.from_pretrained(nom)
    modele.eval()
    return tokenizer, modele


def embed_textes(textes: list[str], nom: str | None = None) -> list[list[float]]:
    """Textes -> vecteurs normalisés (pooling moyen masqué de la dernière couche).

    Pourquoi un pooling moyen ? Un modèle de phrase n'a pas de « vecteur de
    phrase » tout fait : on moyenne les vecteurs de tous les mots en ignorant le
    remplissage (padding), puis on normalise pour que le cosinus soit direct.
    """
    import torch

    if not textes:
        return []
    nom = nom or modele_texte()
    tokenizer, modele = _charger_modele_texte(nom)
    lot = tokenizer(
        list(textes), padding=True, truncation=True, max_length=256, return_tensors="pt"
    )
    with torch.inference_mode():
        sortie = modele(**lot)
    masque = lot["attention_mask"].unsqueeze(-1).float()  # (lot, mots, 1)
    vecteurs = (sortie.last_hidden_state * masque).sum(1) / masque.sum(1).clamp(min=1e-6)
    vecteurs = torch.nn.functional.normalize(vecteurs, dim=-1)
    return vecteurs.tolist()


# --------------------------------------------------------------------------- #
# Transcription + cache disque
# --------------------------------------------------------------------------- #
def chemin_transcription(video: str | Path) -> Path:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    return TRANSCRIPTS_DIR / f"{Path(video).stem}.json"


def lire_transcription(video: str | Path | None = None) -> list[dict] | None:
    """Lit la transcription EN CACHE, sans jamais lancer Whisper (None si absente).

    Important pour l'interface : proposer des suggestions ne doit pas déclencher
    une transcription de plusieurs dizaines de secondes au premier affichage.
    """
    source = Path(video) if video else video_courante()
    cache = chemin_transcription(source)
    if not cache.exists():
        return None
    try:
        charge = json.loads(cache.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    segments = charge.get("segments")
    return segments or None


def transcrire_video(
    video: str | Path | None = None,
    force: bool = False,
    langue: str | None = None,
    modele_whisper: str | None = None,
) -> list[dict]:
    """Transcrit la vidéo (ou relit le cache) et renvoie les segments datés.

    Le cache JSON contient la date de modification de la vidéo : si le fichier
    change, la transcription est refaite. La transcription est la partie lente
    (quelques secondes à quelques minutes) : on ne la refait pas pour rien.
    """
    from whisper_utils import transcrire_fichier

    source = Path(video) if video else video_courante()
    if not source.exists():
        raise ValueError(f"Vidéo introuvable : {source}")
    cache = chemin_transcription(source)
    mtime = source.stat().st_mtime
    if cache.exists() and not force:
        try:
            charge = json.loads(cache.read_text(encoding="utf-8"))
            if abs(float(charge.get("mtime", 0)) - mtime) < 1 and charge.get("segments"):
                return charge["segments"]
        except (json.JSONDecodeError, OSError):
            pass  # cache illisible : on retranscrit

    segments = transcrire_fichier(source, langue=langue, modele=modele_whisper)
    cache.write_text(
        json.dumps(
            {
                "video": source.name,
                "mtime": mtime,
                "modele": modele_whisper or os.environ.get("CLIPRAG_WHISPER_MODEL", "openai/whisper-tiny"),
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return segments


# --------------------------------------------------------------------------- #
# Indexation dans la 2e collection
# --------------------------------------------------------------------------- #
def nb_segments_indexes() -> int:
    """Nombre de segments de paroles déjà en base (0 = pas encore indexé)."""
    return base_paroles._collection.count()  # attribut privé de LangChain


def embeddeur_indexe() -> str | None:
    """Modèle d'embedding utilisé au moment de l'indexation (None si vide)."""
    return (base_paroles._collection.metadata or {}).get("embeddeur")


def indexer_paroles(
    video: str | Path | None = None,
    force: bool = False,
    langue: str | None = None,
    progression=None,
    modele_whisper: str | None = None,
) -> dict:
    """Transcrit puis indexe les paroles. Renvoie {segments, ajoutes, modele}."""
    source = Path(video) if video else video_courante()
    if progression:
        progression(0.05, "Transcription avec Whisper...")
    segments = transcrire_video(source, force=force, langue=langue, modele_whisper=modele_whisper)
    if not segments:
        return {"segments": 0, "ajoutes": 0, "modele": modele_texte()}

    # On remplace l'index précédent de CETTE vidéo (mode une vidéo à la fois)
    anciens = base_paroles.get(include=["metadatas"])["ids"]
    if anciens:
        base_paroles._collection.delete(ids=anciens)

    nom_modele = modele_texte()
    ajoutes = 0
    total = len(segments)
    for depart in range(0, total, BATCH_SIZE):
        lot = segments[depart : depart + BATCH_SIZE]
        textes = [s["texte"] for s in lot]
        base_paroles._collection.add(
            ids=[f"parole_{depart + i:04d}_{s['debut']:06.1f}s" for i, s in enumerate(lot)],
            embeddings=embed_textes(textes, nom_modele),
            documents=textes,
            metadatas=[
                {
                    "debut": float(s["debut"]),
                    "fin": float(s["fin"]),
                    "timestamp": float(s["debut"]),  # même clé que les frames
                    "texte": s["texte"],
                    "video": source.name,
                }
                for s in lot
            ],
        )
        ajoutes += len(lot)
        if progression:
            progression(
                0.05 + 0.9 * min(ajoutes / total, 1.0),
                f"Indexation des paroles... {ajoutes}/{total}",
            )
    # On mémorise le modèle utilisé : indispensable pour comparer les espaces
    try:
        base_paroles._collection.modify(metadata={"embeddeur": nom_modele})
    except Exception:
        pass  # metadata non modifiable selon la version : sans gravité
    if progression:
        progression(1.0, f"{ajoutes} segment(s) indexé(s)")
    return {"segments": total, "ajoutes": ajoutes, "modele": nom_modele}


# --------------------------------------------------------------------------- #
# Recherche
# --------------------------------------------------------------------------- #
def _frames_disponibles() -> list[tuple[float, str, str]]:
    """[(timestamp, nom, chemin)] des frames visuelles : sert à illustrer un moment."""
    metas = base_frames.get(include=["metadatas"])["metadatas"]
    return sorted(
        (
            (float(m["timestamp"]), m["image"], str(FRAMES_DIR / m["image"]))
            for m in metas
            if "timestamp" in m and "image" in m
        ),
        key=lambda x: x[0],
    )


def _frame_proche(timestamp: float, frames: list[tuple[float, str, str]]) -> tuple[float, str, str] | None:
    if not frames:
        return None
    return min(frames, key=lambda f: abs(f[0] - timestamp))


def chercher_paroles(
    question: str, n_results: int = 5, filtre: dict | None = None
) -> list[dict]:
    """Question -> segments de paroles, au format des résultats visuels.

    Chaque résultat contient en plus : `texte`, `debut`, `fin` ; `timestamp` vaut
    le début du segment et `chemin` l'image la plus proche (pour la vignette et
    la lecture).
    """
    if not question or not question.strip():
        return []
    total = nb_segments_indexes()
    if total == 0:
        return []
    # Cohérence : on ne cherche que dans les paroles de la vidéo courante
    conditions: list[dict] = [{"video": video_courante().name}]
    if filtre:  # deux bornes -> deux expressions reliées par $and
        conditions.extend(
            [
                {"debut": {"$gte": float(filtre["debut"])}},
                {"debut": {"$lte": float(filtre["fin"])}},
            ]
        )
    where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    trouves = base_paroles.similarity_search_by_vector_with_relevance_scores(
        embed_textes([question.strip()])[0], k=min(n_results, total), filter=where
    )
    frames = _frames_disponibles()
    resultats: list[dict] = []
    for document, distance in trouves:
        meta = dict(document.metadata)
        proche = _frame_proche(float(meta.get("debut", meta.get("timestamp", 0.0))), frames)
        resultats.append(
            {
                "timestamp": float(meta.get("debut", meta.get("timestamp", 0.0))),
                "debut": float(meta.get("debut", 0.0)),
                "fin": float(meta.get("fin", 0.0)),
                "texte": meta.get("texte", document.page_content),
                "image": proche[1] if proche else "",
                "chemin": proche[2] if proche else "",
                "distance": float(distance),
            }
        )
    return resultats


def recherche_audio_visuel(
    question: str, n_results: int = 5, fenetre: float = 5.0
) -> list[dict]:
    """Fusionne « ce qu'on voit » (SigLIP2) et « ce qu'on entend » (paroles) en RRF."""
    from reranker import regrouper_en_segments
    from video_retriever import search_images

    listes = [search_images(question, n_results), chercher_paroles(question, n_results)]
    listes = [liste for liste in listes if liste]
    if not listes:
        return []
    from reranker import fusion_rrf

    return regrouper_en_segments(fusion_rrf(listes), fenetre=fenetre)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    force = "--force" in sys.argv
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    video = Path(arguments[0]) if arguments else video_courante()

    print(f"Vidéo : {video.name} | modèle texte : {modele_texte()}")
    try:
        resultat = indexer_paroles(
            video,
            force=force,
            progression=lambda f, m: print(f"\r  [{f:4.0%}] {m}", end=""),
        )
    except ValueError as e:  # fichier sans piste audio, par exemple
        raise SystemExit(f"\nIndexation impossible : {e}")
    print()
    print(f"  {resultat['segments']} segment(s) transcrit(s), {resultat['ajoutes']} indexé(s)")
    print(f"  total en base : {nb_segments_indexes()} | embeddeur : {embeddeur_indexe()}")

    for question in ("transformer", "spectrogramme", "détecte la langue"):
        trouves = chercher_paroles(question, 3)
        print(f'\n« {question} » -> {len(trouves)} segment(s)')
        for r in trouves:
            print(
                f"  {mmss(r['debut'])} → {mmss(r['fin'])}  "
                f"cos {1 - r['distance']:.3f}  {r['texte'][:70]}"
            )
