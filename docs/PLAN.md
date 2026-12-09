# Plan d'implémentation ClipRAG (atelier ESSAT Gabès)

Document de travail — validé avant codage. Chaque étape se termine par une commande
de test et un résultat attendu. Aucun fichier existant n'est supprimé ni renommé.

## 0. État des lieux (constaté sur le dépôt)

| Élément | État |
|---|---|
| app.py, siglip_utils.py, video_indexer.py, video_retriever.py | présents, lus |
| whisper_utils.py | **absent** (annoncé dans le brief) → à créer |
| lancer.bat | **absent** → à créer |
| README.md | présent, **vide** → à écrire |
| data/video_courante.txt | **absent** alors que 30 frames de `atelier.mp4` sont indexées → index orphelin |
| distance Chroma | `langchain-chroma` 1.2.0 renvoie `results["distances"]` brut = cosinus. La docstring parle de « relevance score » : c'est trompeur, mais la valeur est bonne. On garde la méthode et on commente. |
| Streamlit 1.68 | `st.video(start_time=, end_time=)`, `st.pills`, `st.segmented_control`, `st.fragment`, `st.status`, `st.audio_input` disponibles |
| Altair 6.4 / pandas 3.1 | déjà installés → aucune dépendance graphique à ajouter |
| PyAV, sentence-transformers, anthropic | non installés |

Conventions conservées : collection `video_frames`, IDs `frame_XXXX_TTTTT.Ts.jpg`,
métadonnées `{image, timestamp}`, dict de résultat `{image, timestamp, chemin, distance}`.
Les accès à `base._collection` (attribut **privé**, donc susceptible de changer entre
versions de langchain-chroma) restent confinés dans `video_indexer.py`, avec commentaire.

## 1. Ordre des étapes

| # | Étape | Fichiers |
|---|---|---|
| 1 | Correctifs de robustesse | video_indexer.py, video_retriever.py, app.py (2 lignes) |
| 2 | C1–C2 identité (textes, palette, logo, favicon) | ui/theme.py, ui/branding.py, .streamlit/config.toml, app.py, lancer.bat, pyproject.toml |
| 3 | B1–B3 refonte UI (structure, cartes, sticky, fix « ▶ Lire ») | ui/i18n.py, ui/components.py, ui/tabs.py, ui/sidebar.py, app.py |
| 4 | A1 reranking RRF + segments | reranker.py |
| 5 | A4 détection de scènes + indexation adaptative | scene_detector.py, video_indexer.py (param `plan` optionnel) |
| 6 | A5 export CSV/JSON, extrait MP4, rapport MD/PDF | export_utils.py |
| 7 | A6 historique + favoris | history.py |
| 8 | A2 réponse LLM (le « G » de RAG) | rag_answer.py |
| 9 | A3 paroles (Whisper) + collection `video_transcript` | whisper_utils.py (créé), transcript_indexer.py |
| 10 | A7 évaluation Recall@k / MRR / précision temporelle | evaluation.py, ui/eval_page.py |
| 11 | A8 multi-vidéos | library.py |
| 12 | A9 indexation en tâche de fond + filtre temporel | index_jobs.py, video_retriever.py (param `filtre`), video_indexer.py |
| 13 | B4–B5 frise globale, chips, toasts, i18n complet, a11y | ui/components.py, ui/tabs.py, ui/sidebar.py |
| 14 | C3 README, .gitignore, lancer.bat, récapitulatif | README.md, .gitignore, lancer.bat |

## 2. Dépendances (une par étape, jamais en avance)

| Étape | Commande | Justification |
|---|---|---|
| 1–3 | aucune | CSS/Altair uniquement |
| 6 | `uv add av` | PyAV : extraction audio (A3) et découpe MP4 **avec piste audio**. Les wheels embarquent FFmpeg ; OpenCV, lui, écrit du MP4 sans son. |
| 6 | `uv add fpdf2` | PDF du rapport (A5) : pur Python, ~1 Mo, pas de binaire système. Optionnel, dégradation en Markdown si absent. |
| 8 | `uv add anthropic` | SDK officiel pour l'API Messages (A2), très léger. Clé lue dans `ANTHROPIC_API_KEY`. |
| 9 | `uv add sentence-transformers` | embeddings texte multilingues de la 2ᵉ collection (A3). Torch étant déjà là, l'ajout net reste modéré (scipy, scikit-learn). |
| 10–13 | aucune | Altair/pandas déjà présents, `threading` en stdlib |

## 3. Contrats préservés et extensions (rétrocompatibles)

- `index_video(progression=None)` : signature **inchangée** ; ajout de paramètres *keyword-only*
  avec défauts neutres : `plan=None` (liste de timestamps à conserver, §A4),
  `job=None` (progression annulable, §A9). `cap.release()` passe en `try/finally`.
- `_chercher(vecteur, n_results)` : ajout de `filtre=None` → `where={"timestamp": {...}}`
  de Chroma pour le filtre temporel (§A9).
- `show_results`, `text_search_tab`, `image_search_tab`, `indexer`, `charger_video` :
  conservés dans app.py, devenus des **délégateurs** vers `ui/tabs.py`.
- Résultats de recherche : dict inchangé ; le reranker **ajoute** des champs
  (`segments`, `score_rrf`) sans en retirer.

## 4. Choix techniques notables

- **Fix « ▶ Lire »** : le timestamp est écrit dans `st.session_state["ts_<onglet>"]` (survie au
  rerun), relu pour `st.video(start_time=...)`, et l'élément reçoit une `key` liée au timestamp
  pour forcer la re-création du lecteur quand on reclique le même instant.
- **A1** : RRF `score = Σ 1/(60 + rang)` sur les listes texte/image, puis fusion des
  timestamps distants de moins de `fenetre` secondes en segments `{debut, fin, score, frames}`.
  C'est aussi la réponse au correctif « pas de frames quasi identiques dans le top-k ».
- **A4** : différence d'histogrammes HSV (Bhattacharyya) sur frames échantillonnées,
  seuil réglable, sortie `{debut, fin, frame_cle}` ; plan de frames = clés de scène
  ∪ échantillonnage `INTERVALLE` → réutilise la boucle `grab/retrieve` existante.
- **A3** : Whisper par fenêtres de 30 s (`return_timestamps`), modèle par défaut léger et
  configurable (`CLIPRAG_WHISPER_MODEL`), 2ᵉ collection `video_transcript` avec
  `paraphrase-multilingual-MiniLM-L12-v2`.
- **A8** : `library.py` n'introduit la collection `video_<hash8>` que si on l'active ;
  le mode une-vidéo reste le défaut (`video_frames`).
- **A9** : thread + `threading.Event` d'annulation, ETA = temps écoulé / fraction restante.
  État du job dans un module dédié (pas dans `st.session_state`, interrogeable par le CLI).

## 5. Livraison par étape

Pour chaque étape : nouveaux fichiers complets, diffs avant/après pour les fichiers existants,
commande `uv add` éventuelle, test CLI, point de contrôle, encadré pédagogique
(principe, lecture du code, « Pourquoi ? », 2 exercices avec piste de solution).

## 6. État final (clôture de l'atelier)

Toutes les étapes du plan ont été livrées et vérifiées une par une :

| Étape | Livré | Test associé |
|---|---|---|
| 1 | correctifs (reprise, `cap.release`, `video_courante`, `mkdir`) | `tests/test_correctifs.py` |
| 2 | C1–C2 identité (palette, logo, slogan, favicon, `.streamlit/config.toml`) | `python -m ui.branding`, `python -m ui.theme` |
| 3 | B1–B3 refonte UI + correctif « ▶ Lire » | `tests/test_ui_logic.py` |
| 4 | A1 RRF + segments | `python reranker.py` |
| 5 | A4 scènes + indexation adaptative | `python scene_detector.py` |
| 6 | A5 export CSV/JSON/extrait MP4/rapport | `python export_utils.py` |
| 7 | A6 journal + favoris | `tests/test_history.py` |
| 8 | A2 réponse LLM (httpx, mode dégradé) | `python rag_answer.py` |
| 9 | A3 paroles (Whisper + MiniLM) | `tests/test_paroles.py` |
| 10 | A7 évaluation (Recall@k, MRR, précision) | `tests/test_evaluation.py` |
| 11 | A8 bibliothèque multi-vidéos | `tests/test_library.py` |
| 12 | A9 indexation en thread + filtre temporel | `tests/test_index_jobs.py` |
| 13 | B4–B5 frise complète, puces, toasts, accessibilité AA | `tests/test_ui_b4b5.py` |
| 14 | C3 README, `.gitignore`, `lancer.bat`, récapitulatif, script `cliprag` | `uv run cliprag --check`, `uv build` |

Dépendances ajoutées : `av` (obligatoire) et `fpdf2` (facultatif, non installé).
Le détail fichier / rôle / fonctions est dans `docs/RECAPITULATIF.md`.
