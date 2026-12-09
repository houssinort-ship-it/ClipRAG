"""RERANKING ClipRAG — fusion RRF et regroupement en segments.

Deux problèmes réglés ici :

1. **Fusion de plusieurs recherches** (texte, image, paroles…). Chaque liste est
   classée séparément ; on combine les rangs avec la RRF (*Reciprocal Rank
   Fusion*) : une frame bien classée dans DEUX listes remonte. Aucun réglage de
   score à calibrer, contrairement à une moyenne pondérée.

       score_rrf(frame) = Σ_listes  1 / (k + rang)      (k = 60 par défaut)

2. **Segments au lieu de frames isolées**. Quatre frames à 10, 11, 12 et 13 s
   décrivent la même action : on les regroupe dans un segment {debut, fin} et on
   garde la meilleure comme vignette. C'est aussi la réponse au « ne pas répéter
   des frames quasi identiques dans le top-k ».

Lancement (démo sur la vidéo indexée) :
    uv run python reranker.py
    uv run python reranker.py "a man replacing a filter bag"
"""
from __future__ import annotations

import sys
from typing import Any

Resultat = dict[str, Any]
Segment = dict[str, Any]

K_RRF = 60  # constante classique de la RRF : amortit l'effet des premiers rangs
FENETRE = 5.0  # secondes : deux frames plus proches décrivent la même action
ECART_IDENTIQUE = 0.25  # s : en dessous, on considère la même image


# --------------------------------------------------------------------------- #
# 1. Fusion RRF
# --------------------------------------------------------------------------- #
def _identifiant(r: Resultat) -> str:
    """Clé d'une frame : son nom de fichier (les IDs Chroma sont ces noms)."""
    return str(r.get("image") or f"{float(r.get('timestamp', 0.0)):.1f}")


def fusion_rrf(
    listes: list[list[Resultat]], k: int = K_RRF, poids: list[float] | None = None
) -> list[Resultat]:
    """Plusieurs listes classées -> une seule liste classée par score RRF.

    - `poids` (optionnel) permet de privilégier une modalité : 1.5 pour le texte,
      1.0 pour l'image, par exemple. Par défaut, poids égal partout.
    - Chaque résultat renvoyé contient `score_rrf` et `rangs` (les rangs obtenus
      dans chaque liste), utiles pour expliquer le classement.
    """
    scores: dict[str, float] = {}
    rangs: dict[str, list[int]] = {}
    infos: dict[str, Resultat] = {}

    for index, liste in enumerate(listes):
        facteur = 1.0 if poids is None or index >= len(poids) else float(poids[index])
        for rang, r in enumerate(liste, start=1):
            cle = _identifiant(r)
            scores[cle] = scores.get(cle, 0.0) + facteur / (k + rang)
            rangs.setdefault(cle, []).append(rang)
            infos.setdefault(cle, dict(r))  # on garde la première version rencontrée

    fusion = []
    for cle, score in scores.items():
        r = dict(infos[cle])
        r["score_rrf"] = score
        r["rangs"] = rangs[cle]
        fusion.append(r)

    # Départage : score RRF, puis similarité cosinus (la plus proche d'abord)
    fusion.sort(key=lambda r: (-r["score_rrf"], r.get("distance", 1.0)))
    for position, r in enumerate(fusion, start=1):
        r["rang_rrf"] = position
    return fusion


def dedupliquer(resultats: list[Resultat], ecart: float = ECART_IDENTIQUE) -> list[Resultat]:
    """Retire les frames quasi identiques (même image à quelques dixièmes près).

    On parcourt du meilleur au moins bon et on écarte tout timestamp déjà couvert.
    """
    gardes: list[Resultat] = []
    for r in resultats:
        t = float(r.get("timestamp", 0.0))
        if all(abs(t - float(g.get("timestamp", 0.0))) > ecart for g in gardes):
            gardes.append(r)
    return gardes


# --------------------------------------------------------------------------- #
# 2. Regroupement en segments
# --------------------------------------------------------------------------- #
def regrouper_en_segments(
    resultats: list[Resultat],
    fenetre: float = FENETRE,
    max_frames: int = 8,
    trier_par: str = "auto",
    ancrage: str = "segment",
) -> list[Segment]:
    """Frames -> segments {debut, fin, score, score_rrf, frames, meilleur}.

    `fenetre` = écart maximal (s) entre deux frames d'un même segment.
    `fenetre <= 0` désactive le regroupement : chaque frame devient un segment
    (comportement utilisé par les tests de l'interface).

    `ancrage` règle la largeur d'un segment :
      - "segment" (défaut) : on compare à la PREMIÈRE frame du segment, donc un
        segment ne dépasse jamais `fenetre` secondes — groupes courts et lisibles ;
      - "precedent" : on chaîne de proche en proche ; avec 1 frame/s et une
        fenêtre de 5 s, tout un plan continu se retrouve dans un seul segment.

    `trier_par` : "auto" trie par score RRF quand il existe, sinon par similarité.
    """
    if not resultats:
        return []

    def score_de(r: Resultat) -> float:
        if trier_par == "similarite":
            return 1.0 - float(r.get("distance", 1.0))
        return float(r.get("score_rrf", 1.0 - float(r.get("distance", 1.0))))

    tries = sorted(resultats, key=lambda r: float(r["timestamp"]))
    if fenetre > 0:
        groupes: list[list[Resultat]] = [[tries[0]]]
        for r in tries[1:]:
            reference = groupes[-1][0] if ancrage == "segment" else groupes[-1][-1]
            if float(r["timestamp"]) - float(reference["timestamp"]) <= fenetre:
                groupes[-1].append(r)
            else:
                groupes.append([r])
    else:  # pas de regroupement demandé
        groupes = [[r] for r in tries]

    segments: list[Segment] = []
    for groupe in groupes:
        groupe = sorted(groupe, key=score_de, reverse=True)[:max_frames]
        meilleur = max(groupe, key=score_de)
        segments.append(
            {
                "debut": min(float(r["timestamp"]) for r in groupe),
                "fin": max(float(r["timestamp"]) for r in groupe),
                "score": 1.0 - float(meilleur.get("distance", 1.0)),
                "score_rrf": float(meilleur.get("score_rrf", 0.0)),
                "frames": groupe,  # du meilleur au moins bon
                "meilleur": meilleur,  # la frame qui sert de vignette
            }
        )
    segments.sort(key=lambda s: (-s["score_rrf"], -s["score"]))
    return segments


def segments_depuis_score(resultats: list[Resultat], fenetre: float = FENETRE) -> list[Segment]:
    """Raccourci lisible : regroupe un simple top-k (aucune fusion RRF)."""
    return regrouper_en_segments(resultats, fenetre=fenetre)


# --------------------------------------------------------------------------- #
# 3. Recherche hybride prête à l'emploi
# --------------------------------------------------------------------------- #
def recherche_hybride(
    question: str | None = None,
    image=None,
    n_results: int = 5,
    fenetre: float = FENETRE,
    k: int = K_RRF,
    filtre: dict | None = None,
    poids: list[float] | None = None,
) -> list[Segment]:
    """Cherche par texte ET/OU par image, fusionne (RRF), puis segmente.

    `n_results` = nombre de frames demandées PAR modalité (on demande un peu
    plus large que le nombre de segments souhaité, la fusion réduisant ensuite).
    `filtre` = {"debut": 10.0, "fin": 30.0} pour restreindre la plage temporelle
    (transmis au retriever dès que l'étape A9 l'accepte).
    """
    from video_retriever import search_images, search_similar_images

    def chercher_texte(q: str):
        if filtre:  # le paramètre n'existe qu'à partir de l'étape A9
            try:
                return search_images(q, n_results, filtre=filtre)
            except TypeError:
                pass
        return search_images(q, n_results)

    def chercher_image(img):
        if filtre:
            try:
                return search_similar_images(img, n_results, filtre=filtre)
            except TypeError:
                pass
        return search_similar_images(img, n_results)

    listes: list[list[Resultat]] = []
    if question and question.strip():
        listes.append(chercher_texte(question))
    if image is not None:
        listes.append(chercher_image(image))
    if not listes:
        return []

    fusion = fusion_rrf(listes, k=k, poids=poids)
    return regrouper_en_segments(fusion, fenetre=fenetre)


# --------------------------------------------------------------------------- #
# Démonstration en ligne de commande
# --------------------------------------------------------------------------- #
def _auto_test() -> None:
    """Vérifie la RRF et le regroupement sur des données fabriquées."""
    f1 = {"image": "f1.jpg", "timestamp": 1.0, "distance": 0.10, "chemin": "f1.jpg"}
    f2 = {"image": "f2.jpg", "timestamp": 2.0, "distance": 0.12, "chemin": "f2.jpg"}
    f3 = {"image": "f3.jpg", "timestamp": 3.0, "distance": 0.30, "chemin": "f3.jpg"}
    # f2 est bien classée dans les DEUX listes : c'est elle qui doit remonter.
    liste_a = [f1, f2, f3]
    liste_b = [f2, f3]
    fusion = fusion_rrf([liste_a, liste_b])
    assert fusion[0]["image"] == "f2.jpg", fusion
    assert fusion[-1]["image"] == "f1.jpg", fusion  # absente de la liste B
    assert len(fusion) == 3 and "score_rrf" in fusion[0]
    print("RRF OK :", [(r["image"], round(r["score_rrf"], 5), r["rangs"]) for r in fusion])

    # regroupement : 4 frames voisines -> 1 segment
    voisines = [
        {"image": f"v{i}.jpg", "timestamp": 10.0 + i, "distance": 0.1 + i / 100, "chemin": ""}
        for i in range(4)
    ]
    segments = regrouper_en_segments(voisines, fenetre=5.0)
    assert len(segments) == 1 and segments[0]["debut"] == 10.0 and segments[0]["fin"] == 13.0
    assert segments[0]["meilleur"]["image"] == "v0.jpg"
    print("Segments OK :", [(s["debut"], s["fin"], round(s["score"], 3)) for s in segments])
    assert len(regrouper_en_segments(voisines, fenetre=0)) == 4
    print("fenetre=0 -> 4 segments (aucun regroupement) OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _auto_test()

    question = sys.argv[1] if len(sys.argv) > 1 else "a technician inspecting a machine"
    print(f"\nRecherche hybride (texte seul) : « {question} »")
    try:
        segments = recherche_hybride(question=question, n_results=6, fenetre=5.0)
    except Exception as e:  # index absent ou modèle non téléchargé
        raise SystemExit(f"Recherche impossible : {e}")
    if not segments:
        raise SystemExit("Aucun résultat : la vidéo est-elle indexée ?")
    from video_indexer import mmss

    for i, s in enumerate(segments, start=1):
        frame = s["meilleur"]["image"]
        print(
            f"  {i}. {mmss(s['debut'])} → {mmss(s['fin'])}  "
            f"cos {s['score']:.3f}  rrf {s['score_rrf']:.5f}  "
            f"{len(s['frames'])} frame(s)  ({frame})"
        )
