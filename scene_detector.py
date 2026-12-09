"""DÉTECTION DE SCÈNES ClipRAG — changements de plan par histogrammes HSV.

Principe : on échantillonne la vidéo (une image toutes les 0,5 s), on calcule
pour chacune un **histogramme HSV normalisé** (couleurs + saturation, sans la
position des pixels), puis on mesure la distance de Bhattacharyya entre deux
histogrammes consécutifs. Un saut net de cette distance = changement de plan.

Pourquoi les histogrammes ? C'est très rapide (aucun modèle), insensible aux
petits mouvements et aux changements de luminosité modérés, et suffisant pour
découper une vidéo d'atelier en plans.

Deux usages :
  1. `detecter_scenes()`  -> [{debut, fin, frame_cle, duree, changement}]
  2. `plan_indexation()`  -> liste de timestamps à indexer : une frame clé par
     scène + une toutes les `intervalle_max` secondes (indexation adaptative).
     Ce plan se branche sur index_video(plan=...) sans changer INTERVALLE.

Lancement : uv run python scene_detector.py
            uv run python scene_detector.py 0.25      (seuil plus sensible)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from video_indexer import INTERVALLE, mmss, video_courante

SEUIL_DEFAUT = 0.35  # 0 = aucune scène, 1 = tout est une scène
PAS_DEFAUT = 0.5  # secondes entre deux images analysées
DUREE_MIN = 1.0  # pas de scène plus courte que ça (bruit)


def signature(frame: np.ndarray) -> np.ndarray:
    """Image BGR -> histogramme HSV 2D normalisé (32 x 32).

    On garde la TEINTE (H, 0-180 chez OpenCV) et la SATURATION (S, 0-256) :
    deux plans différents ont des couleurs très différentes, même si leur
    contenu se ressemble.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def distance_histogrammes(a: np.ndarray, b: np.ndarray) -> float:
    """Distance de Bhattacharyya entre deux histogrammes : 0 (identiques) à 1."""
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def detecter_scenes(
    chemin: Path | str | None = None,
    seuil: float = SEUIL_DEFAUT,
    pas: float = PAS_DEFAUT,
    duree_min: float = DUREE_MIN,
) -> list[dict]:
    """Découpe la vidéo en plans. Chaque scène : debut, fin, frame_cle, duree, changement.

    - `seuil` : distance minimale pour couper (0.35 = valeur sûre pour de la
      vidéo réelle ; baisser à 0.20 pour une vidéo très « cut »).
    - `frame_cle` : le milieu de la scène, la frame la plus représentative.
    - `changement` : la plus grande distance observée DANS la scène (utile pour
      trier les scènes les plus contrastées).
    """
    video = Path(chemin) if chemin else video_courante()
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Impossible d'ouvrir la vidéo {video.name}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        saut = max(1, round(fps * pas))  # nombre de trames entre deux analyses
        pas_reel = saut / fps

        bornes: list[float] = [0.0]  # débuts de scène
        changements: list[float] = [0.0]  # distance au moment de la coupe
        precedent: np.ndarray | None = None
        debut_courant = 0.0
        dernier_t = 0.0
        numero = 0
        while cap.grab():  # grab = avance sans décoder (rapide)
            if numero % saut == 0:
                ok, frame = cap.retrieve()
                if ok:
                    t = numero / fps
                    dernier_t = t
                    sig = signature(frame)
                    if precedent is not None:
                        d = distance_histogrammes(precedent, sig)
                        if d > seuil and t - debut_courant >= duree_min:
                            bornes.append(t)
                            changements.append(d)
                            debut_courant = t
                    precedent = sig
            numero += 1
    finally:
        cap.release()

    fin_video = dernier_t + pas_reel
    scenes: list[dict] = []
    for index, debut in enumerate(bornes):
        fin = bornes[index + 1] if index + 1 < len(bornes) else fin_video
        scenes.append(
            {
                "debut": round(debut, 2),
                "fin": round(fin, 2),
                "duree": round(fin - debut, 2),
                "frame_cle": round(debut + (fin - debut) / 2, 2),
                "changement": round(changements[index], 3),
            }
        )
    return scenes


def plan_indexation(
    chemin: Path | str | None = None,
    intervalle_max: float = INTERVALLE,
    scenes: list[dict] | None = None,
    seuil: float = SEUIL_DEFAUT,
    pas: float = PAS_DEFAUT,
) -> list[float]:
    """Timestamps à indexer : une frame clé par scène + une toutes les `intervalle_max` s.

    Compatible avec l'existant : `intervalle_max=1.0` (valeur d'INTERVALLE)
    redonne pratiquement la grille actuelle, et la fonction ne fait que
    PROPOSER un plan — index_video() continue d'utiliser sa grille par défaut
    tant qu'on ne lui passe pas `plan=`.
    """
    if scenes is None:
        scenes = detecter_scenes(chemin, seuil=seuil, pas=pas)
    if not scenes:
        return []

    proposition: list[float] = [s["frame_cle"] for s in scenes]
    fin_video = scenes[-1]["fin"]
    t = 0.0
    while t < fin_video:
        proposition.append(round(t, 2))
        t += max(0.5, intervalle_max)

    # Nettoyage : tri + suppression des doublons trop proches (0.5 s)
    plan: list[float] = []
    for t in sorted(proposition):
        if not plan or t - plan[-1] >= 0.5:
            plan.append(round(t, 2))
    return plan


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    seuil = float(sys.argv[1]) if len(sys.argv) > 1 else SEUIL_DEFAUT
    video = video_courante()
    scenes = detecter_scenes(video, seuil=seuil)
    print(f"Vidéo : {video.name} | seuil {seuil} | {len(scenes)} scène(s)\n")
    print(f"{'#':>2}  {'début':>6}  {'fin':>6}  {'durée':>6}  {'clé':>6}  changement")
    for i, s in enumerate(scenes, start=1):
        print(
            f"{i:>2}  {mmss(s['debut']):>6}  {mmss(s['fin']):>6}  "
            f"{s['duree']:>5.1f}s  {mmss(s['frame_cle']):>6}  {s['changement']:.3f}"
        )
    plan = plan_indexation(video, scenes=scenes)
    print(f"\nPlan adaptatif : {len(plan)} frames à indexer")
    print("  timestamps :", ", ".join(f"{t:.1f}" for t in plan[:12]), "…" if len(plan) > 12 else "")
