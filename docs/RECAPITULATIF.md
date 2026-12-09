# Récapitulatif ClipRAG — fichier / rôle / fonctions

État au terme de l'atelier (étapes 1 à 14). Règle tenue de bout en bout :
**aucun fichier existant supprimé ni renommé**, `video_indexer.py`,
`video_retriever.py`, `siglip_utils.py` et `app.py` ont seulement été **étendus**,
et tout paramètre ajouté a une valeur par défaut qui conserve l'ancien
comportement.

## 1. Fichiers de l'application

| Fichier | Rôle | Fonctions / classes clés |
|---|---|---|
| `app.py` | point d'entrée Streamlit | `main`, `init_model`, `params_par_defaut`, `show_results`, `text_search_tab`, `image_search_tab`, `indexer`, `charger_video`, `proposer_extrait`, `_indicateurs` |
| `siglip_utils.py` *(existant, inchangé)* | SigLIP2 | `load_siglip_model`, `embed_images`, `embed_image`, `embed_text`, `SIGLIP_MODEL`, `DEVICE` |
| `video_indexer.py` *(existant, étendu)* | extraction + encodage + Chroma | `mmss`, `nb_frames_indexees`, `video_courante`, `_video_par_defaut`, `changer_video`, `index_video(progression, *, plan, video, collection, dossier_frames)` |
| `video_retriever.py` *(existant, étendu)* | recherche visuelle | `_chercher(vecteur, n_results, filtre)`, `search_images(query, n_results, filtre)`, `search_similar_images(img, n_results, filtre)`, `scores_toutes_frames` |
| `whisper_utils.py` *(créé)* | audio + transcription | `load_whisper`, `lire_audio`, `transcrire`, `transcrire_fichier`, `_segments_depuis_marqueurs`, `modele_whisper` |
| `transcript_indexer.py` | paroles indexées | `modele_texte`, `embed_textes`, `lire_transcription`, `transcrire_video`, `indexer_paroles`, `nb_segments_indexes`, `embeddeur_indexe`, `chercher_paroles`, `recherche_audio_visuel` |
| `scene_detector.py` | changements de plan | `signature`, `distance_histogrammes`, `detecter_scenes`, `plan_indexation` |
| `reranker.py` | fusion + segments | `fusion_rrf`, `dedupliquer`, `regrouper_en_segments`, `segments_depuis_score`, `recherche_hybride` |
| `rag_answer.py` | réponse LLM | `cle_api`, `disponible`, `modele`, `preparer_images`, `construire_requete`, `repondre`, `_sources` |
| `export_utils.py` | export / partage | `vers_csv`, `vers_json`, `exporter`, `extraire_extrait`, `_image_cle_avant`, `sonde`, `vers_markdown`, `rapport_pdf` |
| `history.py` | journal + favoris | `entree`, `ajouter`, `filtrer`, `ajouter_favori`, `noter_favori`, `supprimer_favori`, `favoris_tries`, `journal_vers_csv/_json/_markdown`, `lire_journal`, `lire_favoris`, `enregistrer`, `vider_journal`, `vider_favoris` |
| `evaluation.py` | métriques | `charger_jeu`, `jeu_exemple`, `creer_jeu_exemple`, `sauver_jeu`, `evaluer_question`, `evaluer`, `comparer`, `recherche_visuelle/_paroles/_hybride`, `moteurs`, `rapport_markdown`, `rapport_json` |
| `library.py` | multi-vidéos | `empreinte`, `nom_collection`, `dossier_frames`, `collection`, `nb_frames`, `est_actif`, `activer`, `videos_disponibles`, `videos_indexees`, `choisir_video`, `indexer_dans_collection`, `rechercher_videos`, `supprimer_collection` |
| `index_jobs.py` | indexation en thread | `EtatJob` (avec `reste()` et `instantane()`), `demarrer`, `etat`, `jobs`, `jobs_actifs`, `annuler`, `attendre`, `oublier`, `AnnulationDemandee` |

## 2. Interface (`ui/`)

| Fichier | Rôle | Fonctions clés |
|---|---|---|
| `ui/theme.py` | palette, contraste, CSS | `couleur_score`, `contraste`, `_luminance`, `css(mode)` ; constantes `PRIMAIRE`, `ACCENT`, `VERT`, `ORANGE`, `ROUGE`, `SEUIL_BON`, `SEUIL_MOYEN` |
| `ui/branding.py` | marque | `logo_svg`, `slogan`, `titre`, `entete_html`, `favicon` ; `NOM`, `TITRE_FR/EN`, `SLOGAN`, `SLOGAN_EN` |
| `ui/i18n.py` | traductions | `t(cle, langue, **valeurs)`, `normaliser_langue` ; `TEXTES`, `LANGUES` (134 clés par langue) |
| `ui/components.py` | composants visuels | `regrouper_par_fenetre`, `badge_score`, `demander_lecture`, `lecteur`, `carte`, `afficher_resultats`, `afficher_groupes_videos`, `barre_export`, `frise_scores`, `frise_complete`, `suggestions_video`, `chips_suggestions`, `etat_vide`, `entete`, `panneau_indexation` |
| `ui/tabs.py` | les 8 onglets | `onglet_texte`, `onglet_image`, `onglet_voix`, `onglet_paroles`, `onglet_scenes`, `onglet_assistant`, `onglet_evaluation`, `onglet_historique`, `rendre_onglets`, `module_disponible`, `_journaliser`, `_chercher_texte`, `scenes_detectees` |
| `ui/sidebar.py` | barre latérale | `barre_laterale`, `_etat_video`, `_bloc_bibliotheque`, `_appliquer_choix_video`, `infos_video` |
| `ui/eval_page.py` | page d'évaluation | `page_evaluation`, `_charger` |
| `ui/__init__.py` | utilitaires du paquet | `module_disponible` |

## 3. Contrats préservés

| Contrat | Statut |
|---|---|
| Collection Chroma `video_frames` | inchangée (le mode bibliothèque ajoute `video_<hash>`) |
| IDs Chroma = noms de fichiers `frame_XXXX_TTTTT.Ts.jpg` | inchangés |
| Métadonnées `{"image": …, "timestamp": float}` | inchangées |
| Résultat de recherche `{image, timestamp, chemin, distance}` | inchangé (`reranker` ajoute `score_rrf`, `rangs`, `rang_rrf`) |
| `index_video(progression=None)` avec reprise `deja_indexees`, `grab/retrieve`, `BATCH_SIZE` | conservé, params ajoutés **keyword-only** et facultatifs |
| Une seule vidéo à la fois (`changer_video` vide tout) | conservé par défaut |
| `show_results`, `text_search_tab`, `image_search_tab`, `indexer`, `charger_video` | conservés et appelables (délèguent à `ui/`) |
| `SEUIL_EXISTE`, `SEUIL_RESSEMBLE`, `EXTENSIONS`, `init_model` dans `app.py` | conservés (les seuils sont désormais réglables dans la barre latérale) |

## 4. Dépendances ajoutées pendant l'atelier

| Paquet | Étape | Justification |
|---|---|---|
| `av` (PyAV) | 6 | extraction audio 16 kHz et extraits MP4 **avec son** ; FFmpeg absent du système, OpenCV ne lit/écrit pas l'audio |
| `fpdf2` *(facultatif, non installé)* | 6 | rapport PDF ; `rapport_pdf` renvoie `None` s'il est absent |

Aucune autre addition : `httpx` (Assistant), `transformers` + pooling moyen
(paroles) et `altair`/`pandas` (graphiques) étaient déjà présents.

## 5. Correctifs notables apportés en cours de route

1. `cap.release()` en `try/finally` ; `video_courante()` robuste ; `mkdir(parents=True)` ; import `Image` inutilisé retiré ; distance Chroma vérifiée comme **brute**.
2. Bug **« ▶ Lire »** : timestamp stocké dans `st.session_state` (clé par onglet + pointeur global), `key` du lecteur contenant le temps.
3. `index_jobs` refusait mal de changer de vidéo → garde-fou explicite (une première version a mélangé deux vidéos dans `video_frames`, réparé et revérifié).
4. Échange de variables globales de `video_indexer` **non thread-safe** → remplacé par `index_video(..., video=, collection=, dossier_frames=)`.
5. Chroma exige **un seul opérateur** par expression → `{"$and": [...]}` pour les filtres temporels (3 fichiers).
6. Couleurs de score non conformes AA (3,3 et 3,56) → `#15803D` et `#C2410C`, contrôlées par `theme.contraste()`.
7. `suggestions_video` pouvait déclencher Whisper à l'affichage → `lire_transcription()` en lecture seule.
8. Extraction PyAV : `seek` inutilisable sur images clés rares et `pts = dts` refusé par le muxeur MP4 → balayage séquentiel + rebasage conservant l'écart pts/dts.

## 6. Chiffres

- 14 fichiers Python d'application + 7 fichiers `ui/` + `whisper_utils.py`, ~6 400 lignes avec les 8 suites de tests.
- 2 collections Chroma en usage : `video_frames` + `video_transcript` (+ `video_<hash>` en mode bibliothèque).
- 134 clés de traduction FR/EN identiques ; 6 paires de couleurs contrôlées AA.
- 8 suites de tests exécutables, toutes vertes à la clôture.
