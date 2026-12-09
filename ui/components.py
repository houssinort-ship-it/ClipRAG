"""COMPOSANTS ClipRAG — cartes de résultat, badges de score, lecteur, frise.

Point important (bug corrigé) : un clic sur « ▶ Lire » provoque un rerun de
Streamlit, et une variable locale serait perdue. Le timestamp choisi est donc
stocké dans st.session_state, puis relu pour st.video(start_time=...).

Lancement : uv run python -m ui.components
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from ui import i18n, theme
from ui.branding import logo_svg
from video_indexer import mmss

Resultat = dict[str, Any]


# --------------------------------------------------------------------------- #
# Regroupement en segments
# --------------------------------------------------------------------------- #
def regrouper_par_fenetre(resultats: list[Resultat], fenetre: float = 5.0) -> list[dict]:
    """Frames voisines (moins de `fenetre` secondes d'écart) -> un segment.

    Chaque segment : {debut, fin, score, frames, meilleur}. Le meilleur frame est
    celui de plus petite distance (donc la meilleure similarité). Trier par score
    décroissant évite d'afficher quatre fois presque la même image.

    À l'étape A1, reranker.py fournira une version enrichie (RRF) : on l'utilise
    automatiquement si elle est présente.
    """
    if not resultats:
        return []
    try:  # reranker disponible (étape A1) : sa version est la référence
        from reranker import regrouper_en_segments as _pro

        return _pro(resultats, fenetre=fenetre)
    except Exception:  # module absent ou jeu de résultats d'un autre type
        pass

    tries = sorted(resultats, key=lambda r: r["timestamp"])
    groupes: list[list[Resultat]] = [[tries[0]]]
    for r in tries[1:]:
        if r["timestamp"] - groupes[-1][-1]["timestamp"] <= fenetre:
            groupes[-1].append(r)
        else:
            groupes.append([r])

    segments = []
    for groupe in groupes:
        meilleur = min(groupe, key=lambda r: r.get("distance", 1.0))
        segments.append(
            {
                "debut": groupe[0]["timestamp"],
                "fin": groupe[-1]["timestamp"],
                "score": 1.0 - meilleur.get("distance", 1.0),
                "frames": groupe,
                "meilleur": meilleur,
            }
        )
    segments.sort(key=lambda s: -s["score"])
    return segments


# --------------------------------------------------------------------------- #
# Badges et scores
# --------------------------------------------------------------------------- #
def badge_score(similarite: float, langue: str = "fr") -> str:
    """Badge HTML « couleur + libellé » : l'information ne dépend pas de la couleur."""
    couleur, libelle = theme.couleur_score(similarite)
    mot = i18n.t(libelle, langue)
    return (
        f'<span class="clipr-badge {libelle}" title="{couleur}">'
        f"{mot} · {similarite:.2f}</span>"
    )


def _cle(onglet: str, r: Resultat) -> str:
    """Clé de widget stable : le nom de fichier de la frame est unique."""
    return f"{onglet}_{Path(str(r.get('image', r['timestamp']))).stem}"


# --------------------------------------------------------------------------- #
# Lecture (correction du bug « ▶ Lire »)
# --------------------------------------------------------------------------- #
def demander_lecture(onglet: str, timestamp: float) -> None:
    """Mémorise le moment choisi : clé PAR ONGLET + une clé globale pour le lecteur."""
    st.session_state[f"ts_{onglet}"] = float(timestamp)  # clé par onglet
    st.session_state["lecture"] = {"onglet": onglet, "timestamp": float(timestamp)}


def lecteur(chemin: Path | str | None, langue: str = "fr", largeur_hauteur: int = 0) -> None:
    """Lecteur vidéo collant, unique pour toute l'application.

    Le `key` inclut le timestamp : quand on reclique le même instant, Streamlit
    recrée le lecteur et la vidéo repart vraiment de là (sinon il compare
    start_time à l'identique et ne bouge pas).
    """
    with st.container(key="lecteur"):
        if not chemin or not Path(chemin).exists():
            st.info(i18n.t("vide_video_texte", langue))
            return
        demande = st.session_state.get("lecture")
        if not demande:
            st.video(str(chemin))
            return
        ts = float(demande["timestamp"])
        st.caption(
            f"**{i18n.t('lecture_depuis', langue)} {mmss(ts)}** — "
            f"{i18n.t('onglet_' + demande['onglet'], langue)}"
        )
        st.video(
            str(chemin),
            start_time=ts,
            key=f"lecteur_{demande['onglet']}_{ts:.1f}",
        )


# --------------------------------------------------------------------------- #
# Cartes de résultat
# --------------------------------------------------------------------------- #
def carte(
    r: Resultat,
    rang: int,
    onglet: str,
    langue: str = "fr",
    seuil_min: float = 0.0,
    segment: dict | None = None,
    colonne=None,
) -> None:
    """Une carte : vignette, badge de score, rang, segment, et trois actions."""
    zone = colonne if colonne is not None else st.container()
    similarite = 1.0 - r.get("distance", 1.0)
    if similarite < seuil_min:  # filtre « similarité minimale » de la barre latérale
        return
    cle = _cle(onglet, r)

    with zone:
        with st.container(border=True):
            if Path(str(r["chemin"])).exists():
                st.image(str(r["chemin"]), width="stretch")
            st.markdown(
                f'{badge_score(similarite, langue)} '
                f'<span class="clipr-rang">#{rang}</span>',
                unsafe_allow_html=True,
            )
            if segment and segment["fin"] > segment["debut"]:
                st.caption(
                    f"{i18n.t('segment', langue)} "
                    f"{mmss(segment['debut'])} → {mmss(segment['fin'])}"
                )
            else:
                st.caption(f"⏱ {mmss(r['timestamp'])}")
            st.progress(max(0.0, min(similarite, 1.0)))  # barre de score relative

            col_lire, col_fav, col_clip = st.columns(3)
            if col_lire.button(i18n.t("lire", langue), key=f"lire_{cle}", width="stretch"):
                demander_lecture(onglet, r["timestamp"])  # -> st.session_state
            if col_fav.button(i18n.t("favori", langue), key=f"fav_{cle}", width="stretch"):
                from ui import module_disponible

                if module_disponible("history"):  # étape A6 : source unique des favoris
                    import history

                    st.session_state["favoris"] = history.ajouter_favori(
                        history.lire_favoris(), r, onglet=onglet
                    )
                else:  # repli si le module d'historique n'est pas là
                    favoris = st.session_state.setdefault("favoris", [])
                    if not any(f["image"] == r.get("image") for f in favoris):
                        favoris.append(
                            {
                                "image": r.get("image"),
                                "timestamp": r["timestamp"],
                                "chemin": r["chemin"],
                                "onglet": onglet,
                                "note": "",
                            }
                        )
                st.toast(i18n.t("favori_ajoute", langue))
            if col_clip.button(i18n.t("extrait", langue), key=f"clip_{cle}", width="stretch"):
                st.session_state["extrait_demande"] = {
                    "timestamp": r["timestamp"],
                    "onglet": onglet,
                }


def afficher_resultats(
    resultats: list[Resultat],
    onglet: str,
    langue: str = "fr",
    params: dict | None = None,
    colonnes: int = 2,
    grouper: bool = True,
    segments: list[dict] | None = None,
    titre: bool = True,
) -> None:
    """Grille de cartes. Les résultats sont regroupés en segments si demandé.

    `segments` permet de passer des segments DÉJÀ calculés (résultat de la
    fusion RRF de reranker.py) : on ne regroupe alors pas une deuxième fois.
    `titre=False` supprime le sous-titre (utile dans les groupes multi-vidéos).
    """
    params = params or {}
    if not resultats:
        etat_vide("🔍", i18n.t("vide_resultat_titre", langue), i18n.t("vide_resultat_texte", langue))
        return

    seuil_min = float(params.get("seuil_min", 0.0))
    if titre:
        st.subheader(i18n.t("frames_trouvees", langue))

    if segments is not None:
        elements = [(s["meilleur"], s) for s in segments]
    elif grouper:
        segments = regrouper_par_fenetre(resultats, float(params.get("fenetre", 0) or 0))
        elements = [(s["meilleur"], s) for s in segments]
    else:
        elements = [(r, None) for r in resultats]

    elements = [(r, s) for r, s in elements if 1.0 - r.get("distance", 1.0) >= seuil_min]
    if not elements:
        etat_vide("🎚️", i18n.t("vide_resultat_titre", langue), i18n.t("vide_resultat_texte", langue))
        return

    for depart in range(0, len(elements), colonnes):
        tranche = elements[depart : depart + colonnes]
        cols = st.columns(len(tranche))
        for decalage, (r, segment) in enumerate(tranche):
            carte(
                r,
                depart + decalage + 1,
                onglet,
                langue,
                seuil_min,
                segment,
                colonne=cols[decalage],
            )


# --------------------------------------------------------------------------- #
# Indexation en tâche de fond (étape A9)
# --------------------------------------------------------------------------- #
@st.fragment(run_every=2.0)  # le fragment se rafraîchit tout seul toutes les 2 s
def panneau_indexation(langue: str = "fr") -> None:
    """Progression NON bloquante des indexations lancées en arrière-plan.

    Le travail se fait dans index_jobs.py (thread côté serveur) : ce panneau ne
    fait que lire son état. `st.fragment(run_every=...)` évite à l'utilisateur
    de recharger la page pour voir avancer la barre.
    """
    from ui import module_disponible

    if not module_disponible("index_jobs"):
        return
    import index_jobs

    # Jobs terminés depuis le dernier affichage : un toast l'annonce une seule fois
    for identifiant in index_jobs.jobs():
        instantane = index_jobs.etat(identifiant)
        if instantane["etat"] in ("termine", "annule", "erreur"):
            marque = f"notifie_{identifiant}"
            if not st.session_state.get(marque):
                st.session_state[marque] = True
                if instantane["etat"] == "termine":
                    st.toast(f"✅ {instantane['message']}")
                elif instantane["etat"] == "annule":
                    st.toast(f"⛔ {instantane['message']}")

    actifs = index_jobs.jobs_actifs()
    if not actifs:
        return

    for identifiant in actifs:
        etat = index_jobs.etat(identifiant)
        reste = etat["reste"]
        libelle = etat["message"] or "Indexation..."
        if reste:
            libelle = f"{libelle} — ~{reste:.0f} s restantes"
        st.progress(max(0.0, min(float(etat["fraction"]), 1.0)), text=libelle)
        if st.button(
            "⛔ " + i18n.t("annuler", langue), key=f"stop_{identifiant}", width="stretch"
        ):
            index_jobs.annuler(identifiant)
            st.rerun(scope="fragment")


# --------------------------------------------------------------------------- #
# Frise des scores (version simple ; enrichie à l'étape B4)
# --------------------------------------------------------------------------- #
def afficher_groupes_videos(
    groupes: list[dict], langue: str = "fr", params: dict | None = None, colonnes: int = 2
) -> None:
    """Résultats groupés par vidéo (mode bibliothèque, étape A8).

    Un sous-titre par vidéo, puis les cartes de ses meilleures frames. Les clés
    de widgets incluent l'index du groupe : deux vidéos peuvent avoir des noms
    de frames identiques sans collision.
    """
    if not groupes:
        etat_vide(
            "🎬",
            i18n.t("vide_resultat_titre", langue),
            i18n.t("vide_resultat_texte", langue),
        )
        return
    for index, groupe in enumerate(groupes):
        st.markdown(
            f"#### 🎬 {groupe['video']} — "
            f"{i18n.t('similarite', langue)} {groupe['score']:.3f}"
        )
        afficher_resultats(
            groupe["frames"],
            f"biblio{index}",
            langue,
            params,
            colonnes=colonnes,
            grouper=False,
            titre=False,
        )


def frise_scores(resultats: list[Resultat], langue: str = "fr") -> None:
    """Histogramme des similarités des résultats sur l'axe du temps (Altair)."""
    if not resultats:
        return
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(
        [
            {"temps": r["timestamp"], "similarite": 1.0 - r.get("distance", 1.0)}
            for r in sorted(resultats, key=lambda r: r["timestamp"])
        ]
    )
    graphique = (
        alt.Chart(df)
        .mark_bar(color=theme.PRIMAIRE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("temps:Q", title="secondes"),
            y=alt.Y("similarite:Q", title=i18n.t("similarite", langue), scale=alt.Scale(domain=[0, 1])),
            tooltip=["temps:Q", "similarite:Q"],
        )
        .properties(height=140)
    )
    st.altair_chart(graphique, width="stretch")


def frise_complete(
    scores: list[dict],
    top_resultats: list[dict] | None = None,
    langue: str = "fr",
    onglet: str = "texte",
) -> None:
    """Frise chronologique de TOUS les scores, top-k surlignés et clic pour sauter.

    Contrairement à frise_scores (qui ne connaît que le top-k), la courbe montre
    la vidéo entière : on voit si un pic se détache ou si rien ne ressort.
    Un clic sur la courbe déplace le lecteur (via st.session_state).
    """
    if not scores:
        return
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(scores).sort_values("timestamp")
    jalons = {round(float(r["timestamp"]), 2) for r in (top_resultats or [])}
    df["top"] = df["timestamp"].round(2).isin(jalons)

    curseur = alt.selection_point(fields=["timestamp"], nearest=True, on="click", name="frame_sel")
    base_chart = alt.Chart(df)
    aire = base_chart.mark_area(
        color=theme.PRIMAIRE_PALE, opacity=0.75, line={"color": theme.PRIMAIRE, "strokeWidth": 1.5}
    ).encode(
        x=alt.X("timestamp:Q", title="secondes"),
        y=alt.Y("similarite:Q", title=i18n.t("similarite", langue), scale=alt.Scale(domain=[0, 1])),
    )
    points = base_chart.mark_point(size=55, filled=True).encode(
        x="timestamp:Q",
        y="similarite:Q",
        color=alt.condition(
            alt.datum.top, alt.value(theme.PRIMAIRE), alt.value("#9CA3AF")
        ),
        tooltip=[
            alt.Tooltip("timestamp:Q", title="s"),
            alt.Tooltip("similarite:Q", title=i18n.t("similarite", langue), format=".3f"),
            alt.Tooltip("image:N", title="frame"),
        ],
    )
    regle = base_chart.mark_rule(color=theme.PRIMAIRE, strokeWidth=2, opacity=0.6).encode(
        x="timestamp:Q"
    ).transform_filter(curseur)

    graphique = (
        (aire + points + regle)
        .add_params(curseur)
        .properties(height=190, title=i18n.t("frise_titre", langue))
    )
    evenement = st.altair_chart(graphique, on_select="rerun", key=f"frise_{onglet}")

    try:  # clic -> timestamp le plus proche
        choisis = evenement["selection"]["frame_sel"]
    except (KeyError, TypeError):
        choisis = []
    if choisis:
        moment = float(choisis[0]["timestamp"])
        demander_lecture(onglet, moment)
        st.caption(f"⏱ {i18n.t('lecture_depuis', langue)} {mmss(moment)}")

    st.caption(
        f"● {i18n.t('top_k', langue)} ({len(jalons)}) "
        f"· ● {i18n.t('toutes_frames', langue)} ({len(df)})"
    )


def _remplir_champ(valeur: str) -> None:
    """Callback des puces de suggestion : remplit le champ de recherche."""
    st.session_state["champ_texte"] = valeur


def suggestions_video(langue: str = "fr", maximum: int = 3) -> list[str]:
    """Suggestions de requêtes tirées de la vidéo (paroles connues), sinon génériques."""
    propositions: list[str] = []
    try:
        from ui import module_disponible

        if module_disponible("transcript_indexer"):
            import transcript_indexer as ti

            segments = ti.lire_transcription() or []  # cache seul : jamais Whisper ici
            vus: set[str] = set()
            for segment in segments:
                texte = segment["texte"].strip().rstrip(".,!?;:")
                if 8 <= len(texte) <= 42 and texte.lower() not in vus:
                    vus.add(texte.lower())
                    propositions.append(texte)
                if len(propositions) >= maximum:
                    break
    except Exception:  # pas de cache, vidéo sans audio…
        propositions = []
    if not propositions:
        propositions = [
            i18n.t(f"suggestion_{i + 1}", langue) for i in range(maximum)
        ]
    return propositions[:maximum]


def chips_suggestions(langue: str = "fr", onglet: str = "texte", maximum: int = 3) -> None:
    """Puces cliquables : un clic remplit le champ de recherche (callback)."""
    propositions = suggestions_video(langue, maximum)
    if not propositions:
        return
    st.caption(i18n.t("suggestions", langue))
    colonnes = st.columns(len(propositions))
    for index, (colonne, proposition) in enumerate(zip(colonnes, propositions)):
        colonne.button(
            proposition,
            key=f"chip_{onglet}_{index}",
            on_click=_remplir_champ,  # avant le rendu : la clé du champ est libre
            args=(proposition,),
            width="stretch",
        )


# --------------------------------------------------------------------------- #
# États vides et en-tête
# --------------------------------------------------------------------------- #
def barre_export(
    resultats: list[Resultat], onglet: str, langue: str = "fr", question: str = ""
) -> None:
    """Export CSV / JSON / rapport Markdown des résultats affichés (étape A5).

    L'export est proposé seulement si export_utils.py est disponible : aucun
    plantage quand le module n'est pas encore là.
    """
    if not resultats:
        return
    from ui import module_disponible

    if not module_disponible("export_utils"):
        return

    import export_utils  # module de l'étape A5

    with st.expander("⬇️ " + i18n.t("exporter", langue)):
        col_csv, col_json, col_md = st.columns(3)
        col_csv.download_button(
            "CSV",
            data=export_utils.vers_csv(resultats, question).encode("utf-8"),
            file_name="cliprag_resultats.csv",
            mime="text/csv",
            key=f"csv_{onglet}",
            width="stretch",
        )
        col_json.download_button(
            "JSON",
            data=export_utils.vers_json(resultats, question).encode("utf-8"),
            file_name="cliprag_resultats.json",
            mime="application/json",
            key=f"json_{onglet}",
            width="stretch",
        )
        col_md.download_button(
            i18n.t("rapport_md", langue),
            data=export_utils.vers_markdown(question, resultats).encode("utf-8"),
            file_name="cliprag_rapport.md",
            mime="text/markdown",
            key=f"md_{onglet}",
            width="stretch",
        )


def etat_vide(icone: str, titre: str, texte: str, action=None) -> None:
    """État vide soigné : icône, titre, explication, bouton d'action optionnel."""
    st.markdown(
        f"""<div class="clipr-carte" style="text-align:center;padding:1.4rem 1rem">
  <div style="font-size:2rem;line-height:1">{icone}</div>
  <div style="font-weight:700;margin:0.35rem 0;font-size:1.05rem">{titre}</div>
  <div class="clipr-meta">{texte}</div>
</div>""",
        unsafe_allow_html=True,
    )
    if callable(action):
        action()


def entete(langue: str = "fr", taille_logo: int = 44) -> None:
    """En-tête de marque : logo + nom + slogan (rendu en une seule fois)."""
    from ui.branding import slogan, titre

    col_logo, col_titre = st.columns([1, 11], vertical_alignment="center")
    with col_logo:
        st.markdown(logo_svg(taille_logo), unsafe_allow_html=True)
    with col_titre:
        st.title(titre(langue))
        st.caption(slogan(langue))


if __name__ == "__main__":
    import json
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    faux = [
        {"image": "frame_0000_0000.0s.jpg", "timestamp": 0.0, "chemin": "x.jpg", "distance": 0.10},
        {"image": "frame_0001_0001.0s.jpg", "timestamp": 1.0, "chemin": "x.jpg", "distance": 0.12},
        {"image": "frame_0002_0002.0s.jpg", "timestamp": 2.0, "chemin": "x.jpg", "distance": 0.40},
        {"image": "frame_0009_0009.0s.jpg", "timestamp": 9.0, "chemin": "x.jpg", "distance": 0.22},
    ]
    segments = regrouper_par_fenetre(faux, fenetre=5.0)
    print("segments :", json.dumps([(s["debut"], s["fin"], round(s["score"], 3)) for s in segments]))
    assert len(segments) == 2, "deux groupes attendus (0-2 s et 9 s)"
    assert segments[0]["fin"] == 2.0 and segments[0]["debut"] == 0.0
    print("segments OK | badge :", badge_score(0.91))
    print("frise : dépend d'Altair, testée dans l'application")
