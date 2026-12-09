"""PAGE D'ÉVALUATION ClipRAG — mesurer la recherche sans quitter l'interface.

Elle s'appuie entièrement sur evaluation.py (mêmes métriques que la ligne de
commande) : l'atelier peut donc comparer ce qu'il voit à l'écran et ce que dit
le script. Jeu de test : celui de data/eval/jeu.json ou un fichier téléversé.

Lancement (test rapide sans Streamlit) : uv run python -m ui.eval_page
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from ui import i18n


def _charger(chemin: Path, contenu: bytes | None) -> list[dict]:
    """Charge le jeu depuis un fichier téléversé ou depuis le disque (validé)."""
    import evaluation

    if contenu is not None:
        import tempfile

        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp:
            tmp.write(contenu)
            return evaluation.charger_jeu(tmp.name)
    return evaluation.charger_jeu(chemin)


def page_evaluation(params: dict) -> None:
    """Affiche les réglages, lance l'évaluation et montre métriques, tableau et graphique."""
    langue = params["langue"]
    import evaluation

    st.caption(i18n.t("eval_aide", langue))

    col1, col2, col3 = st.columns(3)
    k = col1.slider(i18n.t("eval_k", langue), 1, 10, evaluation.K_DEFAUT, key="eval_k")
    tolerance = col2.slider(
        i18n.t("eval_tolerance", langue), 0.5, 10.0, float(evaluation.TOLERANCE_DEFAUT), 0.5, key="eval_tol"
    )
    moteur = col3.selectbox(
        i18n.t("eval_moteur", langue), list(evaluation.moteurs()), key="eval_moteur"
    )

    fichier = st.file_uploader(i18n.t("eval_jeu", langue), type=["json"], key="eval_fichier")
    defaut = evaluation.creer_jeu_exemple(Path(evaluation.JEU_DEFAUT))
    st.caption(f"Jeu par défaut : `{defaut}`")

    try:
        jeu = _charger(Path(evaluation.JEU_DEFAUT), fichier.getvalue() if fichier else None)
    except ValueError as e:  # JSON invalide, mauvaises clés…
        st.error(str(e))
        return

    st.caption(f"{len(jeu)} question(s) chargée(s)")

    comparer = st.checkbox(i18n.t("eval_comparer", langue), key="eval_comparer")
    if not st.button(i18n.t("eval_lancer", langue), type="primary", key="eval_lancer", width="stretch"):
        return

    with st.spinner("Évaluation en cours..."):
        if comparer:
            bilan = evaluation.comparer(evaluation.moteurs(), jeu, k=k, tolerance=tolerance)
            lignes = bilan["resultats"]
        else:
            mesures = evaluation.evaluer(evaluation.moteurs()[moteur], jeu, k=k, tolerance=tolerance)
            st.session_state["eval_mesures"] = mesures  # réutilisé pour le détail
            lignes = [{"nom": moteur, **{c: v for c, v in mesures.items() if c != "par_question"}}]

    st.session_state["eval_resultat"] = lignes

    # --- Métriques ---------------------------------------------------------
    meilleur = lignes[0]
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric(f"Recall@{k}", f"{meilleur['recall_at_k']:.2f}")
    col_b.metric("MRR", f"{meilleur['mrr']:.2f}")
    col_c.metric("Précision ±s", f"{meilleur['precision_temporelle']:.2f}")
    col_d.metric(i18n.t("latence", langue), f"{meilleur.get('latence_ms') or '—'} ms")

    # --- Tableau -----------------------------------------------------------
    st.dataframe(
        [
            {
                "Moteur": ligne["nom"],
                "Recall@k": ligne["recall_at_k"],
                "MRR": ligne["mrr"],
                "Précision": ligne["precision_temporelle"],
                "Latence (ms)": ligne.get("latence_ms"),
            }
            for ligne in lignes
        ],
        width="stretch",
        hide_index=True,
    )

    # --- Graphique ---------------------------------------------------------
    import altair as alt
    import pandas as pd

    graphique = (
        alt.Chart(pd.DataFrame(lignes))
        .transform_fold(["recall_at_k", "mrr", "precision_temporelle"], as_=["metrique", "valeur"])
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("metrique:N", title=None),
            y=alt.Y("valeur:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("metrique:N", legend=None),
            column=alt.Column("nom:N", title=None),
            tooltip=["nom:N", "metrique:N", "valeur:Q"],
        )
        .properties(height=220)
    )
    st.altair_chart(graphique, width="stretch")

    if not comparer:
        with st.expander(i18n.t("eval_detail", langue)):
            # On réutilise le résultat du calcul précédent : inutile de refaire
            # tourner tout le jeu (coûteux en temps CPU).
            mesures = st.session_state.get("eval_mesures")
            if mesures:
                st.dataframe(mesures["par_question"], width="stretch", hide_index=True)

    # --- Téléchargements ---------------------------------------------------
    col_md, col_json = st.columns(2)
    if not comparer:
        rapport = evaluation.rapport_markdown(mesures)
    else:
        rapport = "\n".join(
            [f"- {l['nom']} : Recall@k {l['recall_at_k']:.3f}, MRR {l['mrr']:.3f}" for l in lignes]
        )
    col_md.download_button(
        i18n.t("eval_rapport", langue),
        data=rapport.encode("utf-8"),
        file_name="cliprag_evaluation.md",
        mime="text/markdown",
        key="eval_md",
        width="stretch",
    )
    col_json.download_button(
        "JSON",
        data=json.dumps(lignes, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="cliprag_evaluation.json",
        mime="application/json",
        key="eval_json",
        width="stretch",
    )


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import evaluation

    exemple = evaluation.jeu_exemple()
    print(f"jeu exemple : {len(exemple)} questions")
    faux = lambda question, k: [  # noqa: E731
        {"timestamp": 5.0, "distance": 0.1},
        {"timestamp": 30.0, "distance": 0.2},
    ][:k]
    mesures = evaluation.evaluer(faux, exemple, k=2, tolerance=3.0, mesurer_temps=False)
    print(f"avec un faux moteur : Recall {mesures['recall_at_k']:.3f} "
          f"MRR {mesures['mrr']:.3f} précision {mesures['precision_temporelle']:.3f}")
    print("page_evaluation utilise les mêmes fonctions que la CLI : OK")
