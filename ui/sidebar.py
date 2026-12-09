"""BARRE LATÉRALE ClipRAG — état de la vidéo, chargement et tous les réglages.

Elle renvoie un dictionnaire `params` utilisé par les onglets : nombre de
résultats, similarité minimale, fenêtre de regroupement, filtre temporel,
seuils OUI/PROCHE, langue et thème. Aucune valeur n'est codée en dur ailleurs.

Lancement : uv run python -m ui.sidebar
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui import i18n
from ui.branding import logo_svg, slogan
from video_indexer import INTERVALLE, nb_frames_indexees, video_courante

EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm"]


@st.cache_data(show_spinner=False)  # un seul sondage par fichier
def infos_video(chemin: str, mtime: float, taille: int) -> dict:
    """Durée, fps et nombre de trames de la vidéo (lecture rapide avec OpenCV).

    `mtime` et `taille` font partie de la clé de cache : dès que le fichier
    change, le sondage est refait. Toute erreur est avalée : une vidéo
    illisible ne doit jamais casser l'interface.
    """
    import cv2

    infos = {"fps": 0.0, "duree": 0.0, "trames": 0, "lisible": False}
    cap = cv2.VideoCapture(str(chemin))
    try:
        if not cap.isOpened():
            return infos
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        trames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        infos.update(
            fps=fps,
            trames=trames,
            duree=trames / fps if fps > 0 else 0.0,
            lisible=True,
        )
    finally:
        cap.release()
    return infos


def _etat_video(langue: str) -> None:
    """Nom, durée, fps, frames indexées : quatre indicateurs compacts."""
    chemin = video_courante()
    nb = nb_frames_indexees()
    if not chemin.exists():
        st.warning(i18n.t("vide_video_titre", langue))
        return
    infos = infos_video(str(chemin), chemin.stat().st_mtime, chemin.stat().st_size)
    st.caption(f"🎞️ **{chemin.name}**")
    col1, col2 = st.columns(2)
    col1.metric(i18n.t("duree", langue), f"{infos['duree']:.1f} s")
    col2.metric(i18n.t("fps", langue), f"{infos['fps']:.0f}")
    col3, col4 = st.columns(2)
    attendues = max(1, int(infos["duree"] / INTERVALLE)) if infos["lisible"] else 0
    col3.metric(i18n.t("trames_indexees", langue), f"{nb}")
    col4.metric("⏱ 1 frame /", f"{INTERVALLE:.0f} s")
    if nb and attendues and nb < attendues * 0.9:
        st.caption(f"Indexation partielle : {nb}/{attendues} frames — relance l'indexation pour reprendre.")
    if not infos["lisible"]:
        st.error("Fichier vidéo illisible (codec ou fichier incomplet).")


def barre_laterale() -> dict:
    """Dessine la barre latérale et renvoie tous les paramètres de la session."""
    with st.sidebar:
        st.markdown(logo_svg(38), unsafe_allow_html=True)
        st.caption(f"**{i18n.t('nom')}** — {slogan(st.session_state.get('langue', 'fr'))}")
        st.divider()

        # Langue et thème
        langue_triee = list(i18n.LANGUES)
        langue = st.selectbox(
            i18n.t("langue", st.session_state.get("langue", "fr")),
            options=langue_triee,
            format_func=lambda code: i18n.LANGUES[code],
            index=langue_triee.index(st.session_state.get("langue", "fr")),
        )
        st.session_state["langue"] = langue
        st.toggle(i18n.t("mode_sombre", langue), key="mode_theme")

        st.divider()
        st.header(i18n.t("video", langue))
        fichier = st.file_uploader(i18n.t("charger_video", langue), type=EXTENSIONS)
        _etat_video(langue)

        multi, video_biblio = _bloc_bibliotheque(langue)

        st.divider()
        st.header(i18n.t("parametres", langue))
        n_results = st.slider(i18n.t("nb_resultats", langue), 1, 12, 4)
        seuil_min = st.slider(i18n.t("seuil_min", langue), 0.0, 0.95, 0.0, 0.05)
        fenetre = st.slider(i18n.t("fenetre", langue), 0.0, 20.0, 5.0, 1.0)

        filtre = None
        with st.expander(i18n.t("filtre_temps", langue)):
            actif = st.checkbox(i18n.t("filtre_temps", langue), key="filtre_actif")
            if actif:
                infos = infos_video(
                    str(video_courante()),
                    video_courante().stat().st_mtime if video_courante().exists() else 0.0,
                    0,
                )
                maximum = max(1.0, round(infos["duree"], 1))
                debut = st.number_input(i18n.t("filtre_debut", langue), 0.0, maximum, 0.0, 1.0)
                fin = st.number_input(
                    i18n.t("filtre_fin", langue), 0.0, maximum, maximum, 1.0
                )
                if fin <= debut:
                    st.warning("La fin doit être après le début.")
                else:
                    filtre = {"debut": float(debut), "fin": float(fin)}

        marge_extrait = 5.0
        with st.expander(i18n.t("extrait_param", langue)):
            marge_extrait = st.slider(i18n.t("marge_extrait", langue), 1.0, 20.0, 5.0, 1.0)

        seuil_existe, seuil_ressemble = 0.90, 0.75
        with st.expander(i18n.t("seuils_image", langue)):
            seuil_existe = st.slider(i18n.t("seuil_existe", langue), 0.5, 0.99, 0.90, 0.01)
            seuil_ressemble = st.slider(
                i18n.t("seuil_ressemble", langue), 0.3, 0.98, 0.75, 0.01
            )
            if seuil_ressemble > seuil_existe:
                st.warning("PROCHE doit rester sous OUI.")

        with st.expander(i18n.t("modeles", langue)):
            from siglip_utils import DEVICE, SIGLIP_MODEL

            st.caption(f"Vision : SigLIP2 `{SIGLIP_MODEL}` ({DEVICE})")
            st.caption("Index : Chroma, collection `video_frames`, distance cosinus")

    return {
        "langue": langue,
        "mode": "sombre" if st.session_state.get("mode_theme") else "clair",
        "n_results": n_results,
        "seuil_min": seuil_min,
        "fenetre": fenetre,
        "filtre": filtre,
        "seuil_existe": seuil_existe,
        "seuil_ressemble": seuil_ressemble,
        "marge_extrait": marge_extrait,
        "fichier": fichier,
        "multi": multi,
        "video_biblio": video_biblio,
    }


def _appliquer_choix_video() -> None:
    """Callback du sélecteur de vidéo : change la vidéo courante sans rien effacer."""
    from ui import module_disponible

    if not module_disponible("library"):
        return
    import library

    nom = st.session_state.get("biblio_video_selection")
    for info in library.videos_indexees():
        if info["nom"] == nom:
            library.choisir_video(info["chemin"])
            return


def _bloc_bibliotheque(langue: str) -> tuple[bool, str | None]:
    """Case « multi-vidéos », sélecteur de vidéo active et bouton d'indexation.

    Renvoie (mode_bibliotheque_actif, nom_de_la_video_selectionnee).
    """
    from ui import module_disponible

    if not module_disponible("library"):
        return False, None
    import library

    with st.expander(i18n.t("biblio_titre", langue)):
        st.caption(i18n.t("biblio_aide", langue))
        multi = st.toggle(
            i18n.t("biblio_mode", langue), value=library.est_actif(), key="biblio_multi"
        )
        if multi != library.est_actif():
            library.activer(multi)

        inventaire = library.videos_indexees()
        if inventaire:
            noms = [info["nom"] for info in inventaire]
            courante = video_courante().name
            st.selectbox(
                i18n.t("biblio_select", langue),
                options=noms,
                index=noms.index(courante) if courante in noms else 0,
                key="biblio_video_selection",
                on_change=_appliquer_choix_video,
            )
        else:
            st.caption(i18n.t("biblio_vide", langue))

        if st.button(i18n.t("biblio_indexer", langue), key="biblio_indexer", width="stretch"):
            with st.status(i18n.t("biblio_indexer", langue), expanded=True) as statut:
                barre = st.progress(0.0)
                try:
                    ajoutees = library.indexer_dans_collection(
                        video_courante(),
                        progression=lambda f, m: barre.progress(f, text=m),
                    )
                    statut.update(label=f"{ajoutees} frame(s) ajoutée(s)", state="complete")
                    st.session_state.message = (
                        "success",
                        f"{ajoutees} frame(s) indexée(s) dans la bibliothèque",
                    )
                except Exception as e:  # message clair, pas de traceback
                    statut.update(label=i18n.t("erreur", langue), state="error")
                    st.session_state.message = ("error", f"Indexation impossible : {e}")
            st.rerun()

        if inventaire:
            st.caption(" · ".join(f"{i['nom']} ({i['frames']})" for i in inventaire))
    return multi, st.session_state.get("biblio_video_selection")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    chemin = video_courante()
    infos = infos_video(str(chemin), chemin.stat().st_mtime, chemin.stat().st_size)
    print(f"{chemin.name} : {infos['duree']:.1f} s, {infos['fps']:.0f} fps, "
          f"{infos['trames']} trames, lisible={infos['lisible']}")
    print(f"{nb_frames_indexees()} frames indexées, 1 frame toutes les {INTERVALLE} s")
