"""TESTS DE L'HISTORIQUE (étape 7) — fonctions pures + session Streamlit.

Lancement : uv run python tests/test_history.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import history

RESULTATS = [
    {"image": "f5.jpg", "timestamp": 5.0, "chemin": "f5.jpg", "distance": 0.10},
    {"image": "f9.jpg", "timestamp": 9.0, "chemin": "f9.jpg", "distance": 0.30},
]


def test_journal():
    journal = history.ajouter([], history.entree("une question", "texte", RESULTATS))
    entree = journal[0]
    assert entree["top_timecode"] == "00:05"
    assert entree["top_score"] == 0.9
    assert entree["nb_resultats"] == 2
    # le plafond de sécurité garde les entrées les plus récentes
    journal = [{"date": str(i), "type": "texte", "requete": ""} for i in range(5)]
    journal = history.ajouter(journal, {"date": "neuf", "type": "texte", "requete": ""}, maximum=3)
    assert len(journal) == 3 and journal[0]["date"] == "neuf"
    assert len(history.filtrer([{"type": "texte"}, {"type": "image"}], "image")) == 1
    print("1. journal : entrée, plafond, filtre par type ....... OK")


def test_favoris():
    favoris: list[dict] = []
    favoris = history.ajouter_favori(favoris, RESULTATS[0], note="la panne", onglet="texte")
    favoris = history.ajouter_favori(favoris, RESULTATS[0], note="doublon")  # ignoré
    assert len(favoris) == 1 and favoris[0]["note"] == "la panne"
    favoris = history.ajouter_favori(favoris, RESULTATS[1], onglet="image")
    assert [f["image"] for f in history.favoris_tries(favoris)] == ["f5.jpg", "f9.jpg"]
    favoris = history.noter_favori(favoris, "f9.jpg", "à montrer")
    assert next(f for f in favoris if f["image"] == "f9.jpg")["note"] == "à montrer"
    favoris = history.supprimer_favori(favoris, "f5.jpg")
    assert len(favoris) == 1
    print("2. favoris : ajout unique, note, tri, suppression .. OK")


def test_exports():
    journal = [history.entree("question", "texte", RESULTATS)]
    favoris = history.ajouter_favori([], RESULTATS[0], note="note test")
    csv = history.journal_vers_csv(journal)
    assert csv.startswith("date,requete,type")
    json_ = history.journal_vers_json(journal, favoris)
    assert '"recherches"' in json_ and '"favoris"' in json_
    md = history.journal_vers_markdown(journal, favoris)
    assert "note test" in md and "00:05" in md
    print("3. exports CSV / JSON / Markdown ................... OK")


def test_session_streamlit():
    """Les fonctions de session doivent remplir st.session_state (2026 Streamlit)."""
    history.enregistrer("depuis la session", "texte", RESULTATS)
    journal = history.lire_journal()
    assert len(journal) == 1 and journal[0]["requete"] == "depuis la session"
    history.vider_journal()
    assert history.lire_journal() == []
    print("4. session : enregistrer() puis vider_journal() ..... OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_journal()
    test_favoris()
    test_exports()
    test_session_streamlit()
    print('{"etape": 7, "statut": "OK"}')
