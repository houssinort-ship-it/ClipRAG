"""RECHERCHE (retriever) : question ou image -> frames de la vidéo les plus proches.

Lancement : uv run python video_retriever.py
"""
from PIL import ImageOps  # Image n'est pas utilisé directement ici

from siglip_utils import embed_image, embed_text
from video_indexer import FRAMES_DIR, base, mmss, nb_frames_indexees

QUESTION = "a technician inspecting a machine"
TOP_K = 5


def _chercher(vecteur, n_results, filtre=None):
    """Vecteur -> n frames les plus proches, de la plus proche à la moins proche.

    Chaque résultat : image, timestamp, chemin de l'image, distance cosinus.

    `filtre` (étape A9) : {"debut": 10.0, "fin": 30.0} restreint la recherche à
    une plage temporelle — c'est le filtre `where` de Chroma, appliqué par la
    base AVANT le classement, donc le top-k reste pertinent. Par défaut None :
    recherche sur toute la vidéo (comportement historique)."""
    nb = nb_frames_indexees()
    if nb == 0:  # vidéo pas encore indexée
        return []
    where = None
    if filtre:
        # Chroma n'accepte qu'UN opérateur par expression : deux bornes -> $and
        where = {
            "$and": [
                {"timestamp": {"$gte": float(filtre["debut"])}},
                {"timestamp": {"$lte": float(filtre["fin"])}},
            ]
        }
    # Vérifié sur langchain-chroma 1.2.0 : la valeur renvoyée est la distance
    # BRUTE de Chroma (ici cosinus, car space="cosine"), pas une similarité.
    # La docstring de LangChain parle de « relevance score » : c'est trompeur.
    # D'où distance = 1 - cosinus, et similarité = 1 - distance.
    trouves = base.similarity_search_by_vector_with_relevance_scores(
        vecteur, k=min(n_results, nb), filter=where
    )
    return [
        dict(
            doc.metadata,
            chemin=str(FRAMES_DIR / doc.metadata["image"]),
            distance=distance,
        )
        for doc, distance in trouves
    ]


def search_images(query, n_results=TOP_K, filtre=None):
    """Question -> embedding SigLIP2 (texte) -> frames les plus proches."""
    if not query.strip():
        return []
    return _chercher(embed_text(query), n_results, filtre=filtre)


def search_similar_images(img, n_results=TOP_K, filtre=None):
    """Image requête -> embedding SigLIP2 (image) -> frames les plus ressemblantes.

    exif_transpose redresse les photos de téléphone prises en mode portrait."""
    return _chercher(embed_image(ImageOps.exif_transpose(img)), n_results, filtre=filtre)


def scores_toutes_frames(query=None, vecteur=None, filtre=None, limite=1500):
    """Similarité cosinus de TOUTES les frames indexées (frise chronologique, étape B4).

    Une seule requête Chroma avec k = nombre de frames : on obtient la courbe
    complète des scores, pas seulement le top-k. Utile pour voir si la vidéo
    contient vraiment le moment cherché (un pic isolé) ou si rien ne ressort
    (courbe plate). `limite` évite d'afficher 10 000 points sur une longue vidéo.
    """
    nb = nb_frames_indexees()
    if nb == 0 or (vecteur is None and not (query or "").strip()):
        return []
    if vecteur is None:
        vecteur = embed_text(query)
    where = None
    if filtre:
        where = {
            "$and": [
                {"timestamp": {"$gte": float(filtre["debut"])}},
                {"timestamp": {"$lte": float(filtre["fin"])}},
            ]
        }
    trouves = base.similarity_search_by_vector_with_relevance_scores(
        vecteur, k=min(nb, limite), filter=where
    )
    return sorted(
        (
            {
                "timestamp": float(doc.metadata["timestamp"]),
                "similarite": 1.0 - float(distance),
                "image": doc.metadata.get("image", ""),
            }
            for doc, distance in trouves
        ),
        key=lambda r: r["timestamp"],
    )


if __name__ == "__main__":
    resultats = search_images(QUESTION)
    if not resultats:
        raise SystemExit("La vidéo n'est pas indexée : lancer d'abord video_indexer.py")
    print(f'Question : "{QUESTION}"')
    for r in resultats:
        print(f"{mmss(r['timestamp'])}  cosinus {1 - r['distance']:.3f}  {r['image']}")