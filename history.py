"""HISTORIQUE ET FAVORIS ClipRAG — journal des recherches et moments marqués.

Deux listes vivent dans `st.session_state` (donc dans la session du navigateur) :

- **journal** : une entrée par recherche (date, requête, type, meilleur moment,
  score, nombre de résultats). Sert à refaire une recherche ou à documenter une
  démonstration.
- **favoris** : les moments marqués ⭐ avec une note libre (« la panne »,
  « à montrer en cours »…).

Les fonctions de calcul sont pures (elles prennent et rendent des listes) : on
peut les tester sans Streamlit. Les fonctions `lire_…` / `enregistrer` sont les
seules à toucher la session.

Lancement : uv run python history.py
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from pathlib import Path

from video_indexer import mmss, video_courante

CLE_JOURNAL = "historique_recherches"  # clé st.session_state
CLE_FAVORIS = "favoris"  # clé st.session_state (déjà utilisée par ui.components)
MAX_ENTREES = 200  # garde-fou mémoire : on oublie les plus anciennes


def _maintenant() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _sim(r: dict) -> float:
    return 1.0 - float(r.get("distance", 1.0))


# --------------------------------------------------------------------------- #
# Journal des recherches
# --------------------------------------------------------------------------- #
def entree(
    requete: str,
    type_recherche: str,
    resultats: list[dict],
    video: str | Path | None = None,
) -> dict:
    """Construit une entrée de journal à partir des résultats d'une recherche."""
    meilleur = resultats[0] if resultats else None
    return {
        "date": _maintenant(),
        "requete": (requete or "").strip(),
        "type": type_recherche,  # texte / image / voix / hybride / paroles
        "video": Path(video or video_courante()).name,
        "nb_resultats": len(resultats),
        "top_timestamp": round(float(meilleur["timestamp"]), 2) if meilleur else None,
        "top_timecode": mmss(float(meilleur["timestamp"])) if meilleur else "",
        "top_score": round(_sim(meilleur), 4) if meilleur else None,
    }


def ajouter(journal: list[dict], nouvelle: dict, maximum: int = MAX_ENTREES) -> list[dict]:
    """Ajoute une entrée en tête et coupe au-delà de `maximum` (les plus récentes restent)."""
    journal = [nouvelle] + list(journal)
    return journal[:maximum]


def filtrer(journal: list[dict], type_recherche: str | None = None) -> list[dict]:
    """Sous-liste par type de recherche (« texte », « image », …)."""
    if not type_recherche:
        return list(journal)
    return [e for e in journal if e.get("type") == type_recherche]


# --------------------------------------------------------------------------- #
# Favoris
# --------------------------------------------------------------------------- #
def ajouter_favori(
    favoris: list[dict], resultat: dict, note: str = "", onglet: str = ""
) -> list[dict]:
    """Marque un moment en favori (une seule fois par frame). Renvoie la liste à jour."""
    identifiant = resultat.get("image") or f"{float(resultat['timestamp']):.1f}"
    if any((f.get("image") or "") == identifiant for f in favoris):
        return list(favoris)
    return list(favoris) + [
        {
            "image": identifiant,
            "timestamp": round(float(resultat["timestamp"]), 2),
            "chemin": resultat.get("chemin", ""),
            "onglet": onglet,
            "note": note,
            "date": _maintenant(),
        }
    ]


def noter_favori(favoris: list[dict], image: str, note: str) -> list[dict]:
    """Change (ou efface) la note d'un favori."""
    return [dict(f, note=note) if f.get("image") == image else f for f in favoris]


def supprimer_favori(favoris: list[dict], image: str) -> list[dict]:
    """Retire un favori de la liste."""
    return [f for f in favoris if f.get("image") != image]


def favoris_tries(favoris: list[dict]) -> list[dict]:
    """Favoris triés dans l'ordre du film (repère chronologique)."""
    return sorted(favoris, key=lambda f: float(f.get("timestamp", 0.0)))


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def journal_vers_csv(journal: list[dict]) -> str:
    """Journal -> texte CSV (colonnes fixes, une ligne par recherche)."""
    champs = ["date", "requete", "type", "video", "nb_resultats", "top_timecode", "top_score"]
    tampon = io.StringIO()
    ecrivain = csv.DictWriter(tampon, fieldnames=champs, extrasaction="ignore")
    ecrivain.writeheader()
    for ligne in journal:
        ecrivain.writerow(ligne)
    return tampon.getvalue()


def journal_vers_json(journal: list[dict], favoris: list[dict] | None = None) -> str:
    """Journal (+ favoris) -> texte JSON bon à archiver."""
    charge = {
        "application": "ClipRAG",
        "exporte_le": _maintenant(),
        "recherches": list(journal),
        "favoris": list(favoris or []),
    }
    return json.dumps(charge, ensure_ascii=False, indent=2)


def journal_vers_markdown(journal: list[dict], favoris: list[dict] | None = None) -> str:
    """Journal -> rapport Markdown (une section par recherche, puis les favoris)."""
    lignes = [
        "# 🎬 ClipRAG — journal de session",
        "",
        "**Pose une question, saute au bon moment.**",
        "",
        f"Recherches : {len(journal)} — Favoris : {len(favoris or [])}",
        "",
        "| Date | Type | Requête | Meilleur moment | Score |",
        "|---|---|---|---|---:|",
    ]
    for e in journal:
        lignes.append(
            f"| {e.get('date', '')} | {e.get('type', '')} | "
            f"{e.get('requete', '')} | {e.get('top_timecode', '')} | "
            f"{e.get('top_score') if e.get('top_score') is not None else '—'} |"
        )
    if favoris:
        lignes += ["", "## ⭐ Favoris", ""]
        for f in favoris_tries(favoris):
            lignes.append(
                f"- `{mmss(float(f['timestamp']))}` — {f.get('note') or '(sans note)'} "
                f"(`{f.get('image', '')}`)"
            )
    lignes.append("")
    return "\n".join(lignes)


# --------------------------------------------------------------------------- #
# Accès à la session Streamlit (seule partie qui dépend de st.session_state)
# --------------------------------------------------------------------------- #
def lire_journal() -> list[dict]:
    """Journal de la session (liste vide si rien encore)."""
    import streamlit as st

    return st.session_state.setdefault(CLE_JOURNAL, [])


def lire_favoris() -> list[dict]:
    """Favoris de la session (même clé que ui.components : « favoris »)."""
    import streamlit as st

    return st.session_state.setdefault(CLE_FAVORIS, [])


def enregistrer(
    requete: str, type_recherche: str, resultats: list[dict], video: str | Path | None = None
) -> None:
    """Ajoute une entrée au journal de la session (appelé par les onglets)."""
    import streamlit as st

    journal = lire_journal()
    st.session_state[CLE_JOURNAL] = ajouter(
        journal, entree(requete, type_recherche, resultats, video)
    )


def vider_journal() -> None:
    import streamlit as st

    st.session_state[CLE_JOURNAL] = []


def vider_favoris() -> None:
    import streamlit as st

    st.session_state[CLE_FAVORIS] = []


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Journal fabriqué : on teste les fonctions pures sans Streamlit.
    resultats = [
        {"image": "frame_0005_0005.0s.jpg", "timestamp": 5.0, "chemin": "x.jpg", "distance": 0.116},
        {"image": "frame_0008_0008.0s.jpg", "timestamp": 8.0, "chemin": "x.jpg", "distance": 0.12},
    ]
    journal: list[dict] = []
    journal = ajouter(journal, entree("a technician inspecting a machine", "texte", resultats))
    journal = ajouter(journal, entree("(image)", "image", resultats[::-1]))
    print(f"journal : {len(journal)} entrées")
    for e in journal:
        print(f"  {e['type']:6} | {e['top_timecode']} | cos {e['top_score']} | {e['requete'][:40]}")

    favoris: list[dict] = []
    favoris = ajouter_favori(favoris, resultats[0], note="la panne", onglet="texte")
    favoris = ajouter_favori(favoris, resultats[0], note="doublon ignoré")  # doit être ignoré
    favoris = ajouter_favori(favoris, resultats[1], onglet="image")
    assert len(favoris) == 2, favoris
    favoris = noter_favori(favoris, "frame_0008_0008.0s.jpg", "à montrer en cours")
    print(f"\nfavoris : {len(favoris)}")
    for f in favoris_tries(favoris):
        print(f"  {mmss(f['timestamp'])} | {f['note'] or '(sans note)'}")

    print(f"\nCSV  : {len(journal_vers_csv(journal))} caractères")
    print(f"JSON : {len(journal_vers_json(journal, favoris))} caractères")
    assert "\"recherches\"" in journal_vers_json(journal, favoris)
    md = journal_vers_markdown(journal, favoris)
    assert "Favoris" in md and "la panne" in md
    print(f"MD   : {len(md)} caractères (tableau + favoris)")
    assert len(supprimer_favori(favoris, "frame_0005_0005.0s.jpg")) == 1
    print("suppression d'un favori : OK")
