"""TESTS DE L'INTERFACE (étape 3) — logique pure, sans navigateur.

Lancement : uv run python tests/test_ui_logic.py

On vérifie ce qui est vérifiable sans navigateur : traductions, couleurs de
score, regroupement en segments, et surtout le MÉCANISME du correctif
« ▶ Lire » (le timestamp doit survivre au rerun dans st.session_state).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from ui import components, i18n, theme


def test_traductions():
    """Les deux langues doivent exposer exactement les mêmes clés."""
    fr, en = set(i18n.TEXTES["fr"]), set(i18n.TEXTES["en"])
    assert fr == en, f"divergence FR/EN : {fr ^ en}"
    assert i18n.t("slogan", "en") == "Ask a question, jump to the right moment."
    assert i18n.t("cle_inconnue") == "cle_inconnue"  # repli, pas de plantage
    print(f"1. i18n : {len(fr)} clés identiques FR/EN ......... OK")


def test_couleurs_de_score():
    """Trois paliers, et un libellé écrit en plus de la couleur (accessibilité)."""
    assert theme.couleur_score(0.95) == (theme.VERT, "fort")
    assert theme.couleur_score(0.75) == (theme.ORANGE, "moyen")
    assert theme.couleur_score(0.10) == (theme.ROUGE, "faible")
    badge = components.badge_score(0.95, "fr")
    # la couleur vient du thème (vert AA #15803D depuis l'étape B5)
    assert "fort" in badge and theme.VERT in badge, badge
    assert "clipr-badge" in badge
    print("2. scores : 3 paliers + libellé dans le badge ...... OK")


def test_regroupement():
    """Deux frames voisines ne doivent donner qu'une seule carte."""
    frames = [
        {"image": "a.jpg", "timestamp": 4.0, "chemin": "a.jpg", "distance": 0.30},
        {"image": "b.jpg", "timestamp": 5.0, "chemin": "b.jpg", "distance": 0.20},
        {"image": "c.jpg", "timestamp": 6.0, "chemin": "c.jpg", "distance": 0.25},
        {"image": "d.jpg", "timestamp": 20.0, "chemin": "d.jpg", "distance": 0.60},
    ]
    segments = components.regrouper_par_fenetre(frames, fenetre=5.0)
    assert len(segments) == 2, segments
    assert (segments[0]["debut"], segments[0]["fin"]) == (4.0, 6.0)
    assert segments[0]["meilleur"]["image"] == "b.jpg"  # la plus petite distance
    assert segments[0]["score"] > segments[1]["score"]  # tri par score
    # fenêtre à 0 : aucun regroupement, on garde les 4 frames
    assert len(components.regrouper_par_fenetre(frames, fenetre=0)) == 4
    print("3. regroupement : 4 frames -> 2 segments .......... OK")


def test_bouton_lire_survit_au_rerun():
    """Le cœur du correctif : le timestamp est dans st.session_state, pas local."""
    components.demander_lecture("texte", 12.0)
    # Un « rerun » reconstruit l'interface : la variable locale serait perdue,
    # mais session_state est conservé par Streamlit.
    assert st.session_state["ts_texte"] == 12.0, "clé par onglet absente"
    assert st.session_state["lecture"] == {"onglet": "texte", "timestamp": 12.0}
    components.demander_lecture("image", 3.0)
    assert st.session_state["ts_image"] == 3.0
    assert st.session_state["ts_texte"] == 12.0, "les onglets se mélangent"
    assert st.session_state["lecture"]["onglet"] == "image"  # dernier clic
    print("4. ▶ Lire : timestamp conservé par onglet + pointeur global ... OK")


def test_css():
    """Le thème doit produire les deux modes et le sélecteur du lecteur collant."""
    clair, sombre = theme.css("clair"), theme.css("sombre")
    assert clair != sombre
    for feuille in (clair, sombre):
        assert '[class*="st-key-lecteur"]' in feuille, "lecteur collant absent"
        assert "--clipr-primaire" in feuille
        assert "clipr-badge" in feuille
    assert theme.FOND_SOMBRE in sombre and theme.FOND_CLAIR in clair
    print("5. thème : 2 modes, lecteur collant, badges ........ OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_traductions()
    test_couleurs_de_score()
    test_regroupement()
    test_bouton_lire_survit_au_rerun()
    test_css()
    print('{"etape": 3, "statut": "OK"}')
