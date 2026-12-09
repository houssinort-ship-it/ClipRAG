"""TESTS B4–B5 (étape 13) — frise complète, suggestions, accessibilité.

Lancement : uv run python tests/test_ui_b4b5.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from ui import components, i18n, theme


def test_contrastes_aa():
    """Tout texte de l'interface doit atteindre le ratio AA (4,5)."""
    paires = {
        "blanc sur violet": ("#FFFFFF", theme.PRIMAIRE),
        "blanc sur vert": ("#FFFFFF", theme.VERT),
        "blanc sur orange": ("#FFFFFF", theme.ORANGE),
        "blanc sur rouge": ("#FFFFFF", theme.ROUGE),
        "texte sur fond clair": (theme.TEXTE_CLAIR, theme.FOND_CLAIR),
        "texte sur fond sombre": (theme.TEXTE_SOMBRE, theme.FOND_SOMBRE),
    }
    for nom, (avant, arriere) in paires.items():
        ratio = theme.contraste(avant, arriere)
        assert ratio >= 4.5, f"{nom} : {ratio} < 4.5"
    print("1. contrastes WCAG : 6 paires ≥ 4,5 ................. OK")


def test_scores_toutes_frames():
    """La frise a besoin de TOUS les scores, pas seulement du top-k."""
    from video_retriever import scores_toutes_frames, search_images

    question = "a technician inspecting a machine"
    scores = scores_toutes_frames(question)
    if not scores:
        print("2. frise : index vide (ignoré)")
        return
    assert len(scores) > 3, len(scores)
    assert [s["timestamp"] for s in scores] == sorted(s["timestamp"] for s in scores)
    assert all(0.0 <= s["similarite"] <= 1.0 for s in scores)
    top = search_images(question, 3)
    temps_top = {round(r["timestamp"], 2) for r in top}
    assert temps_top.issubset({round(s["timestamp"], 2) for s in scores}), "top-k absent de la frise"
    print(f"2. frise : {len(scores)} points, top-k inclus ............ OK")


def test_suggestions():
    """Les puces viennent de la vidéo quand une transcription existe."""
    propositions = components.suggestions_video("fr", 3)
    assert 1 <= len(propositions) <= 3, propositions
    assert all(isinstance(p, str) and p.strip() for p in propositions)
    # un callback doit remplir la clé du champ de texte
    components._remplir_champ("test de suggestion")
    assert st.session_state["champ_texte"] == "test de suggestion"
    print(f"3. suggestions : {propositions[0][:32]}… + callback OK")


def test_i18n_complet():
    """Les deux langues restent alignées après les ajouts B5."""
    fr, en = set(i18n.TEXTES["fr"]), set(i18n.TEXTES["en"])
    assert fr == en, fr ^ en
    for cle in ("frise_titre", "top_k", "toutes_frames", "suggestion_1", "eval_k", "latence"):
        assert cle in fr, cle
    print(f"4. i18n : {len(fr)} clés identiques FR/EN ............ OK")


def test_css_badges_lisibles():
    """Le badge de score porte une couleur ET un libellé (pas de couleur seule)."""
    for score, attendu in ((0.95, "fort"), (0.75, "moyen"), (0.2, "faible")):
        badge = components.badge_score(score, "fr")
        assert attendu in badge, badge
    feuille = theme.css()
    assert "clipr-badge.fort" in feuille and "clipr-badge.moyen" in feuille
    assert "clipr-badge.faible" in feuille
    print("5. badges : couleur + libellé, 3 classes CSS ....... OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_contrastes_aa()
    test_scores_toutes_frames()
    test_suggestions()
    test_i18n_complet()
    test_css_badges_lisibles()
    print('{"etape": 13, "statut": "OK"}')
