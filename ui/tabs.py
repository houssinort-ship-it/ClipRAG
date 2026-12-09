"""ONGLETS ClipRAG — un onglet = une fonction.

Chaque fonction reçoit le dictionnaire `params` renvoyé par ui.sidebar et ne
fait que de l'affichage. Les fonctionnalités des étapes suivantes (paroles,
scènes, assistant, évaluation, historique) affichent pour l'instant un encadré
« bientôt disponible » : l'application reste utilisable à chaque étape.

Lancement : uv run python -m ui.tabs
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from ui import components, i18n, theme
from video_indexer import mmss, video_courante
from video_retriever import search_images, search_similar_images, scores_toutes_frames

# Fonctionnalités à venir : module attendu + étape du plan
A_VENIR = {
    "paroles": ("transcript_indexer.py", "A3 (E9)", "Transcrire la bande-son avec Whisper et chercher dans les paroles."),
    "scenes": ("scene_detector.py", "A4 (E5)", "Détecter les changements de plan et afficher une frise cliquable."),
    "assistant": ("rag_answer.py", "A2 (E8)", "Faire rédiger une réponse en français par un LLM à partir des meilleures frames."),
    "evaluation": ("evaluation.py", "A7 (E10)", "Mesurer Recall@k, MRR et la précision temporelle sur un jeu de test."),
    "historique": ("history.py", "A6 (E7)", "Relire les recherches de la session et gérer les favoris."),
}


def module_disponible(nom: str) -> bool:
    """Le module existe-t-il dans le dossier du projet ? (sans l'importer)"""
    return importlib.util.find_spec(nom) is not None


def _bientot(cle: str, langue: str) -> None:
    """Encadré commun aux fonctionnalités pas encore branchées."""
    module, etape, texte = A_VENIR[cle]
    st.info(
        f"⏳ **{i18n.t('bientot', langue)}** — {texte}\n\n"
        f"*{i18n.t('module_absent', langue, etape=etape, module=module)}*"
    )


def _journaliser(requete: str, type_recherche: str, resultats: list[dict]) -> None:
    """Ajoute la recherche au journal de session (module history, étape A6)."""
    if not module_disponible("history"):
        return
    import history

    history.enregistrer(requete, type_recherche, resultats or [])


def _chercher_texte(question: str, n_results: int, filtre: dict | None):
    """Recherche texte, avec filtre temporel si le retriever le supporte.

    Le paramètre `filtre` n'existe qu'à partir de l'étape A9 : tant qu'il
    manque, la recherche se fait sans filtre (aucune rupture).
    """
    if filtre:
        try:
            return search_images(question, n_results, filtre=filtre)
        except TypeError:
            pass
    return search_images(question, n_results)


# --------------------------------------------------------------------------- #
# Onglets implémentés dès l'étape B3
# --------------------------------------------------------------------------- #
def onglet_texte(params: dict) -> None:
    """Recherche par phrase : SigLIP2 texte -> frames les plus proches.

    Si une image a déjà été envoyée dans l'onglet Image, une case à cocher
    permet de FUSIONNER les deux recherches (RRF, module reranker.py).
    """
    langue = params["langue"]
    if not st.session_state.get("champ_texte"):
        # Puces cliquables (étapes B5) : elles remplissent le champ via un callback
        components.chips_suggestions(langue, "texte")
    question = st.text_input(
        i18n.t("question", langue),
        placeholder=i18n.t("question_placeholder", langue),
        key="champ_texte",
    )
    st.caption(i18n.t("aide_texte", langue))

    image = st.session_state.get("derniere_image_requete")
    fusionner = bool(image is not None) and st.checkbox(
        i18n.t("fusion_image", langue), key="fusion_image"
    )
    if image is not None and fusionner:
        st.caption(i18n.t("fusion_aide", langue))

    if not question.strip():
        return

    # ------------------------------------------------------------------ #
    # Mode bibliothèque : recherche dans TOUTES les vidéos indexées
    # ------------------------------------------------------------------ #
    if params.get("multi") and module_disponible("library"):
        import library

        with st.spinner(i18n.t("recherche_en_cours", langue)):
            groupes = library.rechercher_videos(
                question, params["n_results"], max(2, params["n_results"] // 2)
            )
        if not groupes:
            components.etat_vide(
                "🎬",
                i18n.t("vide_resultat_titre", langue),
                i18n.t("biblio_vide", langue),
            )
            return
        components.afficher_groupes_videos(groupes, langue, params)
        _journaliser(
            question, "bibliothèque", [g["frames"][0] for g in groupes if g["frames"]]
        )
        return

    if fusionner:
        from reranker import recherche_hybride  # import tardif : module de l'étape A1

        with st.spinner(i18n.t("recherche_en_cours", langue)):
            segments = recherche_hybride(
                question=question,
                image=image,
                n_results=params["n_results"],
                fenetre=params.get("fenetre", 5.0),
                filtre=params.get("filtre"),
            )
        components.afficher_resultats(
            [s["meilleur"] for s in segments],
            "texte",
            langue,
            params,
            segments=segments,
            grouper=False,
        )
        _journaliser(question, "hybride", [s["meilleur"] for s in segments])
        components.barre_export([s["meilleur"] for s in segments], "texte", langue, question)
    else:
        with st.spinner(i18n.t("recherche_en_cours", langue)):
            resultats = _chercher_texte(question, params["n_results"], params.get("filtre"))
        components.afficher_resultats(resultats, "texte", langue, params)
        _journaliser(question, "texte", resultats)
        components.barre_export(resultats, "texte", langue, question)
        # Frise complète (B4) : tous les scores + top-k surlignés + clic pour sauter
        components.frise_complete(
            scores_toutes_frames(question, filtre=params.get("filtre")),
            resultats,
            langue,
            "texte",
        )

    st.session_state.setdefault("derniere_requete", {"texte": question, "onglet": "texte"})


def onglet_image(params: dict) -> None:
    """Recherche par image : verdict OUI / PROCHE / NON puis frames ressemblantes."""
    langue = params["langue"]
    uploaded = st.file_uploader(
        i18n.t("deposer_image", langue), type=["jpg", "jpeg", "png", "webp"], key="image_query"
    )
    if uploaded is None:
        return
    try:
        img = Image.open(uploaded)
        img.load()
    except (UnidentifiedImageError, OSError):
        st.error(i18n.t("image_illisible", langue))
        return

    col_query, _ = st.columns([1, 2])
    col_query.image(img, caption=i18n.t("image_requete", langue))
    st.session_state["derniere_image_requete"] = img  # réutilisable par la fusion RRF

    with st.spinner(i18n.t("recherche_en_cours", langue)):
        resultats = search_similar_images(img, params["n_results"])

    if resultats:
        score = 1.0 - resultats[0]["distance"]
        if score >= params["seuil_existe"]:
            st.success(f"{i18n.t('oui', langue)} (cosinus {score:.2f})")
        elif score >= params["seuil_ressemble"]:
            st.warning(f"{i18n.t('proche', langue)} (cosinus {score:.2f})")
        else:
            st.error(f"{i18n.t('non', langue)} (cosinus {score:.2f})")
    components.afficher_resultats(resultats, "image", langue, params)
    _journaliser("(image envoyée)", "image", resultats)
    components.barre_export(resultats, "image", langue, "")
    components.frise_scores(resultats, langue)


def onglet_voix(params: dict) -> None:
    """Recherche par la voix : micro -> Whisper -> texte -> SigLIP2.

    Nécessite whisper_utils.py (étape A3). Sans lui, on explique quoi faire.
    """
    langue = params["langue"]
    if not module_disponible("whisper_utils"):
        st.info(
            "⏳ **" + i18n.t("bientot", langue) + "** — Dicte ta question, Whisper la "
            "transcrit, puis SigLIP2 cherche la frame correspondante.\n\n"
            "*" + i18n.t("module_absent", langue, etape="A3 (E9)", module="whisper_utils.py") + "*"
        )
        return

    from whisper_utils import lire_audio, transcrire  # import tardif : module optionnel

    audio = st.audio_input("🎙️ Enregistre ta question (5 à 10 s)")
    if audio is None:
        return
    with st.spinner("Transcription avec Whisper..."):
        question = transcrire(lire_audio(audio.getvalue()))
    st.success(f"« {question} »")
    with st.spinner(i18n.t("recherche_en_cours", langue)):
        resultats = _chercher_texte(question, params["n_results"], params.get("filtre"))
    components.afficher_resultats(resultats, "voix", langue, params)


# --------------------------------------------------------------------------- #
# Onglets branchés aux étapes suivantes
# --------------------------------------------------------------------------- #
def onglet_paroles(params: dict) -> None:
    """Onglet Paroles : Whisper transcrit la bande-son, puis on cherche DANS le texte.

    Deux modes : paroles seules (collection `video_transcript`) ou fusion
    visuel + audio par RRF (module reranker, étape A1).
    """
    langue = params["langue"]
    if not module_disponible("transcript_indexer"):
        _bientot("paroles", langue)
        return

    import transcript_indexer as ti  # module de l'étape A3

    video = video_courante()
    col1, col2 = st.columns([1, 2])
    col1.metric(i18n.t("paroles_segments", langue), ti.nb_segments_indexes())
    col2.caption(
        f"{i18n.t('paroles_modele', langue)} : `{ti.modele_texte()}`  \n"
        f"Whisper : `{os.environ.get('CLIPRAG_WHISPER_MODEL', 'openai/whisper-tiny')}`"
    )

    if st.button(
        i18n.t("paroles_indexer", langue), key="indexer_paroles", type="primary", width="stretch"
    ):
        with st.status(i18n.t("paroles_indexer", langue), expanded=True) as statut:
            barre = st.progress(0.0)
            try:
                resultat = ti.indexer_paroles(
                    video, progression=lambda f, m: barre.progress(f, text=m)
                )
                if resultat["segments"] == 0:
                    statut.update(label=i18n.t("paroles_sans_audio", langue), state="error")
                else:
                    statut.update(
                        label=f"{resultat['ajoutes']} segment(s) indexé(s)", state="complete"
                    )
                    st.session_state.message = (
                        "success",
                        f"{resultat['ajoutes']} segment(s) de paroles indexé(s)",
                    )
            except ValueError as e:  # vidéo sans audio, fichier illisible…
                statut.update(label=i18n.t("paroles_sans_audio", langue), state="error")
                st.session_state.message = ("error", f"Paroles non indexées : {e}")
            except Exception as e:  # jamais de traceback brut
                statut.update(label=i18n.t("erreur", langue), state="error")
                st.session_state.message = ("error", f"Indexation impossible : {e}")
        st.rerun()

    if ti.nb_segments_indexes() == 0:
        components.etat_vide(
            "💬", i18n.t("paroles_segments", langue), i18n.t("paroles_vides", langue)
        )
        return

    question = st.text_input(
        i18n.t("paroles_question", langue),
        placeholder="ex. spectrogramme",
        key="champ_paroles",
    )
    fusion = st.checkbox(i18n.t("paroles_fusion", langue), key="fusion_paroles")
    if not question.strip():
        return

    with st.spinner(i18n.t("recherche_en_cours", langue)):
        if fusion:
            segments = ti.recherche_audio_visuel(
                question, params["n_results"], params.get("fenetre", 5.0)
            )
            resultats = [s["meilleur"] for s in segments]
            components.afficher_resultats(
                resultats, "paroles", langue, params, segments=segments, grouper=False
            )
        else:
            resultats = ti.chercher_paroles(
                question, params["n_results"], params.get("filtre")
            )
            if not resultats:
                components.etat_vide(
                    "🔍",
                    i18n.t("vide_resultat_titre", langue),
                    i18n.t("paroles_vides", langue),
                )
                return
            components.afficher_resultats(resultats, "paroles", langue, params)

    # --- Texte transcrit, cliquable --------------------------------------
    st.subheader(f"💬 {i18n.t('paroles_texte', langue)}")
    for i, r in enumerate(resultats):
        col_txt, col_btn = st.columns([5, 1])
        col_txt.markdown(
            f"**{mmss(r.get('debut', r['timestamp']))} → {mmss(r.get('fin', r['timestamp']))}** "
            f"· cos {1 - r['distance']:.3f}  \n{r.get('texte', '')}"
        )
        if col_btn.button(i18n.t("lire", langue), key=f"paroles_lire_{i}", width="stretch"):
            components.demander_lecture("paroles", float(r.get("debut", r["timestamp"])))

    _journaliser(question, "paroles", resultats)
    components.barre_export(resultats, "paroles", langue, question)


def onglet_scenes(params: dict) -> None:
    """Onglet Scènes : détection des changements de plan, frise cliquable et
    indexation adaptative (une frame clé par scène)."""
    langue = params["langue"]
    if not module_disponible("scene_detector"):
        _bientot("scenes", langue)
        return

    from scene_detector import detecter_scenes, plan_indexation
    from video_indexer import index_video, video_courante

    langue = params["langue"]
    chemin = video_courante()
    if not chemin.exists():
        components.etat_vide("📼", i18n.t("vide_video_titre", langue), i18n.t("vide_video_texte", langue))
        return

    st.caption(i18n.t("indexation_adaptative", langue))
    seuil = st.slider(i18n.t("seuil_scene", langue), 0.10, 0.80, 0.35, 0.05, key="seuil_scene")
    scenes = scenes_detectees(str(chemin), chemin.stat().st_mtime, seuil)
    st.metric(i18n.t("scenes_trouvees", langue), len(scenes))

    if not scenes:
        st.warning(i18n.t("aucune_scene", langue))
        return

    # --- Frise : une barre par scène, sélection cliquable ------------------
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(scenes)
    df["numero"] = range(1, len(df) + 1)
    df["etiquette"] = df.apply(
        lambda r: f"#{int(r['numero'])} {mmss(r['debut'])}", axis=1
    )
    selection = alt.selection_point(fields=["numero"], name="scene_sel")
    graphique = (
        alt.Chart(df)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("debut:Q", title="secondes"),
            x2="fin:Q",
            y=alt.Y("numero:O", title=i18n.t("scene", langue), sort="descending"),
            color=alt.condition(
                selection, alt.value(theme.PRIMAIRE), alt.value(theme.PRIMAIRE_PALE)
            ),
            tooltip=["etiquette:N", "debut:Q", "fin:Q", "duree:Q", "changement:Q"],
        )
        .add_params(selection)
        .properties(height=max(120, 26 * len(df)), title=i18n.t("frise_scenes", langue))
    )
    evenement = st.altair_chart(graphique, on_select="rerun", key="frise_scenes")

    numeros = []
    try:  # sélection Altair -> numéro de scène
        numeros = [int(p["numero"]) for p in evenement["selection"]["scene_sel"]]
    except (KeyError, IndexError, TypeError):
        numeros = []
    if numeros and 1 <= numeros[0] <= len(scenes):
        components.demander_lecture("scenes", scenes[numeros[0] - 1]["debut"])

    # --- Navigation simple (toujours disponible, sans dépendre du clic) ----
    choix = st.selectbox(
        i18n.t("aller_scene", langue),
        options=list(range(len(scenes))),
        format_func=lambda i: f"#{i + 1} — {mmss(scenes[i]['debut'])} → {mmss(scenes[i]['fin'])}",
        key="choix_scene",
    )
    col_lire, col_indexer = st.columns(2)
    if col_lire.button(i18n.t("lire", langue), key="lire_scene", width="stretch"):
        components.demander_lecture("scenes", scenes[choix]["debut"])

    if col_indexer.button(
        i18n.t("indexer_par_scene", langue), key="indexer_scenes", width="stretch"
    ):
        plan = plan_indexation(str(chemin), intervalle_max=max(1.0, params.get("fenetre", 5.0)), scenes=scenes)
        with st.status(i18n.t("indexer_par_scene", langue), expanded=True) as statut:
            barre = st.progress(0.0)
            try:
                ajoutees = index_video(
                    progression=lambda f, m: barre.progress(f, text=m), plan=plan
                )
                statut.update(label=f"{ajoutees} frame(s) ajoutée(s) (plan de {len(plan)})", state="complete")
                st.session_state.message = ("success", f"{ajoutees} frame(s) indexée(s) via les scènes")
            except Exception as e:  # message clair, pas de traceback
                statut.update(label=i18n.t("erreur", langue), state="error")
                st.session_state.message = ("error", f"Indexation impossible : {e}")
        st.rerun()

    # --- Liste des scènes avec lecture directe ----------------------------
    st.subheader(f"🎞️ {len(scenes)} {i18n.t('scenes_trouvees', langue)}")
    for i, scene in enumerate(scenes[:20]):
        col_txt, col_btn = st.columns([4, 1])
        col_txt.markdown(
            f"**#{i + 1}** `{mmss(scene['debut'])} → {mmss(scene['fin'])}` — "
            f"{i18n.t('duree_scene', langue)} {scene['duree']:.1f} s · "
            f"changement {scene['changement']:.2f}"
        )
        if col_btn.button(i18n.t("lire", langue), key=f"scene_btn_{i}", width="stretch"):
            components.demander_lecture("scenes", scene["debut"])


@st.cache_data(show_spinner=False)
def scenes_detectees(chemin: str, mtime: float, seuil: float) -> list[dict]:
    """Détection mise en cache : le seuil, le fichier et sa date font la clé."""
    from scene_detector import detecter_scenes

    return detecter_scenes(chemin, seuil=seuil)


def onglet_assistant(params: dict) -> None:
    """Onglet Assistant : réponse rédigée par un modèle de vision (étape A2).

    Sans clé API, l'onglet explique quoi faire (mode dégradé) et affiche
    quand même les frames : l'application ne plante jamais.
    """
    langue = params["langue"]
    if not module_disponible("rag_answer"):
        _bientot("assistant", langue)
        return

    import rag_answer  # module de l'étape A2

    question = st.text_input(
        i18n.t("assistant_question", langue),
        placeholder=i18n.t("question_placeholder", langue),
        key="question_assistant",
    )
    if not rag_answer.disponible():
        st.info(
            f"**{i18n.t('cle_absente_titre', langue)}** — "
            f"{i18n.t('cle_absente_texte', langue)}"
        )
    else:
        st.caption(f"{i18n.t('modele_assistant', langue)} : `{rag_answer.modele()}`")

    if not st.button(i18n.t("repondre", langue), key="bouton_assistant", type="primary"):
        return
    if not question.strip():
        st.warning(i18n.t("question", langue))
        return

    with st.spinner(i18n.t("recherche_en_cours", langue)):
        frames = _chercher_texte(question, params["n_results"], params.get("filtre"))
    if not frames:
        components.etat_vide(
            "🔍", i18n.t("vide_resultat_titre", langue), i18n.t("vide_resultat_texte", langue)
        )
        return

    with st.spinner(i18n.t("repondre", langue)):
        reponse = rag_answer.repondre(question, frames, langue=langue)

    # --- Réponse ----------------------------------------------------------
    st.subheader(i18n.t("repondre", langue))
    if reponse["mode"] == "llm":
        st.markdown(reponse["texte"])
        st.caption(f"{i18n.t('modele_assistant', langue)} : `{reponse['modele']}`")
    elif reponse["mode"] == "degrade":
        st.info(reponse["texte"])
    else:
        st.error(reponse["texte"])

    # --- Sources cliquables ----------------------------------------------
    if reponse["sources"]:
        st.caption(f"**{i18n.t('sources_citees', langue)}**")
        for i, ts in enumerate(reponse["sources"]):
            if st.button(f"▶ {mmss(ts)}", key=f"source_{i}_{ts:.1f}"):
                components.demander_lecture("assistant", ts)

    # --- Frames envoyées --------------------------------------------------
    st.caption(
        f"**{i18n.t('frames_envoyees', langue)}** "
        f"({min(len(frames), rag_answer.MAX_FRAMES)} / {len(frames)})"
    )
    # grouper=False : ce sont exactement les frames envoyées au modèle
    components.afficher_resultats(
        frames[: rag_answer.MAX_FRAMES], "assistant", langue, params, grouper=False
    )
    _journaliser(question, "assistant", frames)


def onglet_evaluation(params: dict) -> None:
    """Onglet Évaluation : délègue à ui/eval_page.py (étape A7)."""
    langue = params["langue"]
    if not module_disponible("evaluation"):
        _bientot("evaluation", langue)
        return

    from ui.eval_page import page_evaluation

    st.subheader("📊 " + i18n.t("eval_titre", langue))
    st.caption(i18n.t("eval_aide", langue))
    page_evaluation(params)


def _prefill_question(requete: str) -> None:
    """Callback « ↻ Relancer » : remplit le champ de recherche de l'onglet Texte."""
    st.session_state["champ_texte"] = requete


def onglet_historique(params: dict) -> None:
    """Onglet Historique : journal des recherches de la session + favoris notés."""
    langue = params["langue"]
    if not module_disponible("history"):
        _bientot("historique", langue)
        return

    import history  # module de l'étape A6

    journal = history.lire_journal()
    favoris = history.lire_favoris()

    col1, col2 = st.columns(2)
    col1.metric(i18n.t("recherches", langue), len(journal))
    col2.metric(i18n.t("favoris_titre", langue), len(favoris))

    # ------------------------------------------------------------------ #
    # Journal des recherches
    # ------------------------------------------------------------------ #
    st.subheader(f"🕘 {i18n.t('journal', langue)}")
    if not journal:
        st.info(i18n.t("aucune_recherche", langue))
    else:
        import pandas as pd

        tableau = pd.DataFrame(journal)[
            ["date", "type", "requete", "top_timecode", "top_score", "nb_resultats"]
        ]
        st.dataframe(tableau, width="stretch", hide_index=True)

        col_csv, col_json, col_md = st.columns(3)
        col_csv.download_button(
            "CSV",
            data=history.journal_vers_csv(journal).encode("utf-8"),
            file_name="cliprag_journal.csv",
            mime="text/csv",
            key="journal_csv",
            width="stretch",
        )
        col_json.download_button(
            "JSON",
            data=history.journal_vers_json(journal, favoris).encode("utf-8"),
            file_name="cliprag_journal.json",
            mime="application/json",
            key="journal_json",
            width="stretch",
        )
        col_md.download_button(
            i18n.t("rapport_md", langue),
            data=history.journal_vers_markdown(journal, favoris).encode("utf-8"),
            file_name="cliprag_journal.md",
            mime="text/markdown",
            key="journal_md",
            width="stretch",
        )

        # Rejouer les 5 dernières recherches en un clic
        for i, e in enumerate(journal[:5]):
            col_txt, col_btn = st.columns([5, 1])
            col_txt.caption(
                f"{e['date'][11:16]} · {e['type']} · « {e['requete']} » "
                f"→ {e['top_timecode'] or '—'}"
            )
            if col_btn.button(
                i18n.t("refaire", langue),
                key=f"refaire_{i}",
                width="stretch",
                # Callback : il s'exécute AVANT le prochain rendu, ce qui autorise
                # l'écriture de st.session_state["champ_texte"] (clé d'un widget
                # déjà instancié plus tôt dans ce run).
                on_click=_prefill_question,
                args=(e["requete"],),
            ):
                pass  # tout se passe dans le callback ; le rerun est automatique

        if st.button(i18n.t("vider_journal", langue), key="vider_journal"):
            history.vider_journal()
            st.rerun()

    # ------------------------------------------------------------------ #
    # Favoris notés
    # ------------------------------------------------------------------ #
    st.subheader(f"⭐ {i18n.t('favoris_titre', langue)}")
    if not favoris:
        st.info(i18n.t("aucun_favori", langue))
        return

    for f in history.favoris_tries(favoris):
        with st.container(border=True):
            col_img, col_texte, col_actions = st.columns([1, 3, 1])
            chemin = f.get("chemin")
            if chemin and Path(chemin).exists():
                col_img.image(chemin, width="stretch")
            col_texte.markdown(
                f"**{mmss(float(f['timestamp']))}** — {f.get('note') or '—'}\n\n"
                f"<span class='clipr-meta'>{f.get('date', '')[:16].replace('T', ' ')}</span>",
                unsafe_allow_html=True,
            )
            note = col_texte.text_input(
                i18n.t("note", langue),
                value=f.get("note", ""),
                key=f"note_{f['image']}",
                placeholder="ex. la panne",
            )
            if col_actions.button(
                i18n.t("lire", langue), key=f"fav_lire_{f['image']}", width="stretch"
            ):
                components.demander_lecture("historique", float(f["timestamp"]))
            if col_actions.button(
                i18n.t("enregistrer_note", langue),
                key=f"fav_note_{f['image']}",
                width="stretch",
                help=i18n.t("note", langue),
            ):
                st.session_state["favoris"] = history.noter_favori(favoris, f["image"], note)
                st.toast(i18n.t("favori_ajoute", langue))
                st.rerun()
            if col_actions.button(
                i18n.t("supprimer", langue), key=f"fav_suppr_{f['image']}", width="stretch"
            ):
                st.session_state["favoris"] = history.supprimer_favori(favoris, f["image"])
                st.rerun()

    if st.button(i18n.t("vider_favoris", langue), key="vider_favoris"):
        history.vider_favoris()
        st.rerun()


# --------------------------------------------------------------------------- #
# Assemblage
# --------------------------------------------------------------------------- #
def rendre_onglets(params: dict) -> None:
    """Crée les huit onglets et dessine celui qui correspond à chacun."""
    langue = params["langue"]
    onglets = st.tabs(
        [
            i18n.t("onglet_texte", langue),
            i18n.t("onglet_image", langue),
            i18n.t("onglet_voix", langue),
            i18n.t("onglet_paroles", langue),
            i18n.t("onglet_scenes", langue),
            i18n.t("onglet_assistant", langue),
            i18n.t("onglet_evaluation", langue),
            i18n.t("onglet_historique", langue),
        ]
    )
    fonctions = (
        onglet_texte,
        onglet_image,
        onglet_voix,
        onglet_paroles,
        onglet_scenes,
        onglet_assistant,
        onglet_evaluation,
        onglet_historique,
    )
    for onglet, fonction in zip(onglets, fonctions):
        with onglet:
            try:
                fonction(params)
            except Exception as e:  # jamais de traceback brut dans l'interface
                st.error(f"{i18n.t('erreur', langue)} : {e}")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for nom in ("whisper_utils", "reranker", "transcript_indexer", "export_utils"):
        print(f"{nom:22} présent : {module_disponible(nom)}")
    print("onglets déclarés :", ", ".join(i18n.t(f"onglet_{c}") for c in
          ("texte", "image", "voix", "paroles", "scenes", "assistant", "evaluation", "historique")))
    print("à venir :", {k: v[1] for k, v in A_VENIR.items()})
