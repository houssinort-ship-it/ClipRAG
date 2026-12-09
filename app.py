"""STREAMLIT APP : ClipRAG — recherche dans une vidéo (SigLIP2 + Chroma)

- recherche par texte : question -> frames les plus proches -> lecture au bon moment
- recherche par image : image requête -> frames ressemblantes + verdict OUI / PROCHE / NON

Lancement : uv run streamlit run app.py (ou double-clic sur lancer.bat)

Depuis l'étape B1, app.py n'est plus qu'un point d'entrée : l'interface est
découpée dans le dossier ui/ (theme, branding, i18n, components, tabs, sidebar).
Les anciennes fonctions (show_results, text_search_tab, image_search_tab,
indexer, charger_video) restent appelables : elles délèguent à ui/.
"""
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from siglip_utils import DEVICE, SIGLIP_MODEL, load_siglip_model
from ui import components, i18n, sidebar, tabs, theme
from ui.branding import favicon
from video_indexer import (
    INTERVALLE,
    VIDEOS_DIR,
    changer_video,
    index_video,
    nb_frames_indexees,
    video_courante,
)
from video_retriever import search_images, search_similar_images

# Configuration
st.set_page_config(
    layout="wide",
    page_title="ClipRAG : SigLIP2 + Chroma",
    page_icon=favicon(),  # 🎬, ou assets/favicon.png s'il existe
)
SEUIL_EXISTE, SEUIL_RESSEMBLE = 0.90, 0.75  # valeurs par défaut (réglables dans la barre latérale)
EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm"]  # vidéos acceptées


@st.cache_resource(show_spinner="Chargement de SigLIP2...")
def init_model():
    return load_siglip_model()  # chargé une seule fois pour tout le serveur


def params_par_defaut(**remplacements) -> dict:
    """Réglages utilisés quand une fonction est appelée hors de main()."""
    base = {
        "langue": st.session_state.get("langue", "fr"),
        "mode": "sombre" if st.session_state.get("mode_theme") else "clair",
        "n_results": 4,
        "seuil_min": 0.0,
        "fenetre": 5.0,
        "filtre": None,
        "seuil_existe": SEUIL_EXISTE,
        "seuil_ressemble": SEUIL_RESSEMBLE,
    }
    base.update(remplacements)
    return base


def show_results(resultats, onglet, params=None):
    """Frames retrouvées en cartes (rang, badge de score, segment, actions).

    Délègue à ui.components : plus de colonnes brutes, et le bouton « ▶ Lire »
    écrit le timestamp dans st.session_state (voir demander_lecture)."""
    params = params or params_par_defaut()
    components.afficher_resultats(resultats, onglet, params["langue"], params)


def text_search_tab(n_results, params=None):
    """Onglet texte historique : délègue à ui.tabs.onglet_texte."""
    params = params or params_par_defaut(n_results=n_results)
    tabs.onglet_texte(params)


def image_search_tab(n_results, params=None):
    """Onglet image historique : délègue à ui.tabs.onglet_image."""
    params = params or params_par_defaut(n_results=n_results)
    tabs.onglet_image(params)


def indexer():
    """Indexation avec barre de progression ; renvoie (type de message, texte)."""
    barre = st.progress(0.0, text="Lecture de la vidéo...")
    try:
        n = index_video(progression=lambda f, m: barre.progress(f, text=m))
        return "success", f"{n} nouvelle(s) frame(s) indexée(s) !"
    except Exception as e:  # vidéo absente ou illisible : message clair
        return "error", f"Indexation impossible : {e}"


def charger_video(fichier):
    """Vidéo téléversée -> copiée dans data/videos/, remplace la vidéo courante
    et est indexée. Ne fait rien si c'est déjà la vidéo courante."""
    nouvelle = VIDEOS_DIR / Path(fichier.name).name
    deja_courante = (
        nouvelle.resolve() == video_courante().resolve()
        and nouvelle.exists()
        and nouvelle.stat().st_size == fichier.size
    )
    if deja_courante:
        return

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    nouvelle.write_bytes(fichier.getbuffer())
    changer_video(nouvelle)  # vide l'index de l'ancienne vidéo
    st.session_state.message = indexer()
    st.rerun()


def _indicateurs(nb: int, langue: str) -> None:
    """Quatre st.metric sous l'en-tête : frames, durée, fps, cadence d'indexation."""
    chemin = video_courante()
    infos = {"duree": 0.0, "fps": 0.0}
    if chemin.exists():
        infos = sidebar.infos_video(str(chemin), chemin.stat().st_mtime, chemin.stat().st_size)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(i18n.t("trames_indexees", langue), nb)
    col2.metric(i18n.t("video", langue), chemin.stem[:18] or "—")
    col3.metric(i18n.t("duree", langue), f"{infos['duree']:.1f} s")
    col4.metric(i18n.t("fps", langue), f"{infos['fps']:.0f}")


def proposer_extrait(demande: dict, params: dict, langue: str) -> None:
    """Bouton « ✂ Extrait » : découpe le MP4 autour du moment et propose le téléchargement."""
    from ui import module_disponible

    if not module_disponible("export_utils"):
        st.info(
            f"✂ Extrait demandé à {components.mmss(demande['timestamp'])} : "
            "l'export MP4 arrive à l'étape A5 (module export_utils.py)."
        )
        return

    import export_utils  # module de l'étape A5

    with st.status(i18n.t("extrait_en_cours", langue), expanded=False) as statut:
        try:
            infos = export_utils.extraire_extrait(
                demande["timestamp"], marge=float(params.get("marge_extrait", 5.0))
            )
            statut.update(
                label=f"✂ {i18n.t('extrait_pret', langue)} "
                f"{components.mmss(infos['debut'])} → {components.mmss(infos['fin'])}",
                state="complete",
            )
        except Exception as e:  # message clair, jamais de traceback
            statut.update(label=i18n.t("erreur", langue), state="error")
            st.error(f"Extrait impossible : {e}")
            return

    st.video(str(infos["chemin"]))
    st.download_button(
        i18n.t("telecharger", langue),
        data=infos["chemin"].read_bytes(),
        file_name=infos["chemin"].name,
        mime="video/mp4",
        key="telecharger_extrait",
        width="stretch",
    )


def main():
    init_model()
    # Thème AVANT la barre latérale : il dépend du mode mémorisé (case à cocher).
    st.markdown(theme.css("sombre" if st.session_state.get("mode_theme") else "clair"),
                unsafe_allow_html=True)

    params = sidebar.barre_laterale()  # tous les réglages viennent de la barre latérale
    langue = params["langue"]
    components.entete(langue)  # logo + « 🎬 ClipRAG : retrouve l'instant exact » + slogan

    if params["fichier"] is not None:
        charger_video(params["fichier"])

    nb = nb_frames_indexees()
    _indicateurs(nb, langue)

    col_etat, col_action = st.columns([3, 1], vertical_alignment="bottom")
    col_etat.caption(f"{video_courante().name} — 1 frame toutes les {INTERVALLE} s")
    libelle = i18n.t("indexer" if nb == 0 else "reindexer", langue)
    if col_action.button(libelle, type="primary" if nb == 0 else "secondary", width="stretch"):
        from ui import module_disponible

        if module_disponible("index_jobs"):  # étape A9 : thread, UI non bloquée
            import index_jobs

            index_jobs.demarrer()
        else:  # repli historique : indexation bloquante avec barre de progression
            st.session_state.message = indexer()
        st.rerun()

    components.panneau_indexation(langue)  # barre de progression du job en cours

    if message := st.session_state.pop("message", None):
        getattr(st, message[0])(message[1])  # st.success ou st.error

    if demande := st.session_state.pop("extrait_demande", None):
        proposer_extrait(demande, params, langue)

    if nb == 0:
        components.etat_vide(
            "🎬", i18n.t("vide_index_titre", langue), i18n.t("vide_index_texte", langue)
        )
        return

    # Colonne gauche : lecteur collant | colonne droite : les huit onglets
    col_video, col_onglets = st.columns([1, 1], gap="medium")
    with col_video:
        components.lecteur(video_courante(), langue)
    with col_onglets:
        tabs.rendre_onglets(params)


main()
