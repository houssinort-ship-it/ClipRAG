"""ÉVALUATION ClipRAG — mesurer la qualité de la recherche sur un jeu de test.

Un jeu de test est un fichier JSON :

    [
      {"question": "the technician changes the filter", "attendu": [12, 15]},
      {"question": "spectrogramme",                      "attendu": [13]}
    ]

`attendu` = les moments (secondes) où se trouve VRAIMENT la réponse. Jusqu'à
plusieurs timestamps : une seule réponse correcte suffit.

Trois métriques :
- **Recall@k** : part des questions pour lesquelles une réponse attendue est
  trouvée dans les k premiers résultats (0 = tout raté, 1 = tout trouvé).
- **MRR** (Mean Reciprocal Rank) : moyenne de 1/rang du PREMIER bon résultat.
  Répond « le bon moment arrive-t-il tôt ? ». 1 = toujours en tête.
- **Précision temporelle** : qualité du placement dans le temps.
  score = 1 - écart/tolérance, borné à 0. 1 = pile sur le moment, 0 = au-delà
  de la tolérance. C'est la métrique propre à la vidéo (un « à peu près » n'est
  pas un « exactement » comme dans un moteur de recherche classique).

La fonction de recherche est INJECTÉE (`recherche(question, k)`), donc on peut
évaluer le visuel, les paroles, la fusion… ou un faux moteur dans les tests.

Lancement :
    uv run python evaluation.py --init                  (crée data/eval/jeu.json)
    uv run python evaluation.py                         (évalue le retriever visuel)
    uv run python evaluation.py --retriever paroles --k 3
    uv run python evaluation.py --comparer              (visuel / paroles / hybride)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "data" / "eval"
JEU_DEFAUT = EVAL_DIR / "jeu.json"
K_DEFAUT = 5
TOLERANCE_DEFAUT = 3.0  # secondes

# --------------------------------------------------------------------------- #
# Jeu de test
# --------------------------------------------------------------------------- #
def charger_jeu(chemin: str | Path = JEU_DEFAUT) -> list[dict]:
    """Lit et VALIDE le jeu de test. Lève ValueError avec un message clair."""
    chemin = Path(chemin)
    if not chemin.exists():
        raise ValueError(f"Jeu de test introuvable : {chemin}")
    try:
        donnees = json.loads(chemin.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON invalide dans {chemin.name} : {e}") from e
    if not isinstance(donnees, list) or not donnees:
        raise ValueError("Le jeu doit être une liste non vide de questions.")

    jeu = []
    for index, item in enumerate(donnees, start=1):
        if not isinstance(item, dict) or "question" not in item or "attendu" not in item:
            raise ValueError(f"Question {index} : clés « question » et « attendu » obligatoires.")
        attendus = item["attendu"] if isinstance(item["attendu"], list) else [item["attendu"]]
        try:
            attendus = [float(t) for t in attendus]
        except (TypeError, ValueError) as e:
            raise ValueError(f"Question {index} : « attendu » doit être une liste de secondes.") from e
        jeu.append({"question": str(item["question"]).strip(), "attendu": attendus})
    return jeu


def jeu_exemple() -> list[dict]:
    """Modèle de jeu, à adapter à la vidéo indexée."""
    return [
        {"question": "a technician inspecting a machine", "attendu": [5.0, 8.0]},
        {"question": "a person holding a tool", "attendu": [12.0]},
        {"question": "a close-up of a device", "attendu": [20.0, 24.0]},
    ]


def creer_jeu_exemple(chemin: str | Path = JEU_DEFAUT) -> Path:
    """Écrit le jeu modèle s'il n'existe pas encore."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if not chemin.exists():
        chemin.write_text(json.dumps(jeu_exemple(), ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin


def sauver_jeu(jeu: list[dict], chemin: str | Path = JEU_DEFAUT) -> Path:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(jeu, ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin


# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
def evaluer_question(
    resultats: list[dict], attendus: list[float], tolerance: float = TOLERANCE_DEFAUT
) -> dict:
    """Compare le top-k d'une question aux moments attendus.

    Renvoie {rang, ecart, hit, precision} :
    - `rang`   : position du premier résultat dans la tolérance (None si aucun) ;
    - `ecart`  : écart en secondes de ce premier bon résultat ;
    - `precision` : 1 - (meilleur écart / tolérance), borné à 0.
    """
    temps = [float(r["timestamp"]) for r in resultats or []]
    if not temps or not attendus:
        return {"rang": None, "ecart": None, "hit": False, "precision": 0.0}

    meilleur_ecart = min(abs(t - a) for t in temps for a in attendus)
    rang = None
    ecart = None
    for position, t in enumerate(temps, start=1):
        distance = min(abs(t - a) for a in attendus)
        if distance <= tolerance:
            rang, ecart = position, distance
            break
    precision = max(0.0, 1.0 - meilleur_ecart / tolerance) if tolerance > 0 else 0.0
    return {
        "rang": rang,
        "ecart": round(ecart, 2) if ecart is not None else None,
        "hit": rang is not None,
        "precision": round(precision, 4),
    }


def evaluer(
    recherche,
    jeu: list[dict],
    k: int = K_DEFAUT,
    tolerance: float = TOLERANCE_DEFAUT,
    mesurer_temps: bool = True,
    prechauffer: bool = True,
) -> dict:
    """Applique `recherche(question, k)` à tout le jeu et calcule les métriques.

    `prechauffer` lance une requête jetable avant la mesure : sans cela, la
    première mesure inclurait le chargement du modèle (~10 s) et la latence
    moyenne serait fausse.
    """
    lignes: list[dict] = []
    temps_total = 0.0
    if mesurer_temps and prechauffer and jeu:
        try:
            recherche(jeu[0]["question"], 1)
        except Exception:
            pass  # un préchauffage raté ne doit pas empêcher l'évaluation
    for item in jeu:
        depart = time.perf_counter()
        resultats = recherche(item["question"], k) or []
        if mesurer_temps:
            temps_total += time.perf_counter() - depart
        detail = evaluer_question(resultats, item["attendu"], tolerance)
        lignes.append(
            {
                "question": item["question"],
                "attendu": item["attendu"],
                "trouves": [round(float(r["timestamp"]), 1) for r in resultats[:k]],
                **detail,
            }
        )

    nb = len(lignes)
    recall = sum(1 for ligne in lignes if ligne["hit"]) / nb if nb else 0.0
    mrr = (
        sum(1.0 / ligne["rang"] for ligne in lignes if ligne["rang"]) / nb if nb else 0.0
    )
    precision = sum(ligne["precision"] for ligne in lignes) / nb if nb else 0.0
    return {
        "recall_at_k": round(recall, 4),
        "mrr": round(mrr, 4),
        "precision_temporelle": round(precision, 4),
        "k": k,
        "tolerance": tolerance,
        "nb_questions": nb,
        "latence_ms": round(1000 * temps_total / nb, 1) if (nb and mesurer_temps) else None,
        "par_question": lignes,
    }


def comparer(
    configurations: dict[str, object],
    jeu: list[dict],
    k: int = K_DEFAUT,
    tolerance: float = TOLERANCE_DEFAUT,
) -> dict:
    """Évalue plusieurs moteurs sur le MÊME jeu et désigne le meilleur.

    `configurations` : {"visuel": recherche_visuelle, "paroles": recherche_paroles, …}
    Le meilleur est celui du plus haut Recall@k, puis du meilleur MRR.
    """
    resultats = []
    for nom, recherche in configurations.items():
        mesures = evaluer(recherche, jeu, k=k, tolerance=tolerance)
        resultats.append({"nom": nom, **{c: v for c, v in mesures.items() if c != "par_question"}})
    resultats.sort(key=lambda r: (-r["recall_at_k"], -r["mrr"]))
    return {
        "k": k,
        "tolerance": tolerance,
        "resultats": resultats,
        "meilleure": resultats[0]["nom"] if resultats else None,
    }


# --------------------------------------------------------------------------- #
# Moteurs de recherche prêts à l'emploi
# --------------------------------------------------------------------------- #
def recherche_visuelle(question: str, k: int = K_DEFAUT) -> list[dict]:
    """Le retriever SigLIP2 (frames)."""
    from video_retriever import search_images

    return search_images(question, k)


def recherche_paroles(question: str, k: int = K_DEFAUT) -> list[dict]:
    """Le retriever des paroles (Whisper + MiniLM)."""
    from transcript_indexer import chercher_paroles

    return chercher_paroles(question, k)


def recherche_hybride(question: str, k: int = K_DEFAUT) -> list[dict]:
    """Fusion visuel + paroles (RRF) -> meilleures frames de chaque segment."""
    from transcript_indexer import recherche_audio_visuel

    return [s["meilleur"] for s in recherche_audio_visuel(question, k)] or recherche_visuelle(question, k)


def moteurs() -> dict:
    """Les moteurs proposés en ligne de commande et dans l'interface."""
    return {
        "visuel": recherche_visuelle,
        "paroles": recherche_paroles,
        "hybride": recherche_hybride,
    }


# --------------------------------------------------------------------------- #
# Rapports
# --------------------------------------------------------------------------- #
def rapport_markdown(mesures: dict, jeu: list[dict] | None = None) -> str:
    """Rapport lisible d'une évaluation (métriques + détail par question)."""
    lignes = [
        "# 🎬 ClipRAG — rapport d'évaluation",
        "",
        f"- **Date** : {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        f"- **Questions** : {mesures['nb_questions']}",
        f"- **k** : {mesures['k']} | **tolérance** : {mesures['tolerance']} s",
        "",
        "| Métrique | Valeur |",
        "|---|---:|",
        f"| Recall@{mesures['k']} | {mesures['recall_at_k']:.3f} |",
        f"| MRR | {mesures['mrr']:.3f} |",
        f"| Précision temporelle | {mesures['precision_temporelle']:.3f} |",
        f"| Latence moyenne | {mesures['latence_ms'] or '—'} ms |",
        "",
        "| Question | Attendu | Trouvé | Rang | Écart |",
        "|---|---|---|---:|---:|",
    ]
    for ligne in mesures["par_question"]:
        lignes.append(
            f"| {ligne['question']} | {ligne['attendu']} | "
            f"{ligne['trouves']} | {ligne['rang'] or '—'} | {ligne['ecart'] or '—'} |"
        )
    lignes.append("")
    return "\n".join(lignes)


def rapport_json(mesures: dict) -> str:
    return json.dumps(mesures, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# Ligne de commande
# --------------------------------------------------------------------------- #
def _cli() -> int:
    analyseur = argparse.ArgumentParser(description="Évaluation du retriever ClipRAG")
    analyseur.add_argument("--jeu", default=str(JEU_DEFAUT), help="fichier JSON du jeu de test")
    analyseur.add_argument("--k", type=int, default=K_DEFAUT)
    analyseur.add_argument("--tolerance", type=float, default=TOLERANCE_DEFAUT)
    analyseur.add_argument("--retriever", default="visuel", choices=list(moteurs()))
    analyseur.add_argument("--comparer", action="store_true", help="compare tous les moteurs")
    analyseur.add_argument("--init", action="store_true", help="crée le jeu modèle")
    analyseur.add_argument("--rapport", action="store_true", help="écrit un rapport Markdown")
    arguments = analyseur.parse_args()

    if arguments.init:
        chemin = creer_jeu_exemple(Path(arguments.jeu))
        print(f"Jeu modèle écrit : {chemin} ({len(jeu_exemple())} questions)")
        print("Adapte les timestamps attendus à ta vidéo, puis relance sans --init.")
        return 0

    try:
        jeu = charger_jeu(arguments.jeu)
    except ValueError as e:
        print(f"ERREUR : {e}")
        print("Astuce : uv run python evaluation.py --init")
        return 1

    if arguments.comparer:
        comparaison = comparer(moteurs(), jeu, k=arguments.k, tolerance=arguments.tolerance)
        print(f"Comparaison sur {len(jeu)} question(s), k={arguments.k}, tolérance={arguments.tolerance}s\n")
        print(f"{'moteur':<10} {'Recall@k':>9} {'MRR':>7} {'Précision':>10} {'Latence':>9}")
        for r in comparaison["resultats"]:
            latence = f"{r['latence_ms']} ms" if r.get("latence_ms") is not None else "—"
            print(
                f"{r['nom']:<10} {r['recall_at_k']:>9.3f} {r['mrr']:>7.3f} "
                f"{r['precision_temporelle']:>10.3f} {latence:>9}"
            )
        print(f"\nMeilleur moteur : {comparaison['meilleure']}")
        return 0

    mesures = evaluer(moteurs()[arguments.retriever], jeu, k=arguments.k, tolerance=arguments.tolerance)
    print(f"Retriever « {arguments.retriever} » sur {mesures['nb_questions']} question(s)")
    print(f"  Recall@{mesures['k']}          : {mesures['recall_at_k']:.3f}")
    print(f"  MRR                 : {mesures['mrr']:.3f}")
    print(f"  Précision temporelle: {mesures['precision_temporelle']:.3f} (tolérance {mesures['tolerance']} s)")
    print(f"  Latence moyenne     : {mesures['latence_ms']} ms")
    print()
    for ligne in mesures["par_question"]:
        marque = "OK " if ligne["hit"] else "RATÉ"
        print(
            f"  [{marque}] {ligne['question'][:44]:<44} attendu {ligne['attendu']} "
            f"trouvé {ligne['trouves']} rang {ligne['rang'] or '—'}"
        )
    if arguments.rapport:
        chemin = EVAL_DIR / f"rapport_eval_{datetime.now():%Y-%m-%d_%H-%M-%S}.md"
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(rapport_markdown(mesures), encoding="utf-8")
        print(f"\nRapport écrit : {chemin}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(_cli())
