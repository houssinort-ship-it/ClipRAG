# 🎬 ClipRAG

**Pose une question, saute au bon moment.**

ClipRAG cherche **dans une vidéo** — par texte, par image ou par la voix — et
renvoie le **moment exact** (timecode) où se trouve ce que l'on cherche, avec
lecture immédiate de la vidéo à cet instant.

Atelier de **l'ESSAT Gabès**. Le projet s'appelait « VideoRAG » dans les premiers
supports : l'écriture officielle est désormais **ClipRAG**.

> 📷 *Capture d'écran prévue : `assets/capture.png`* (à ajouter — l'interface
> s'ouvre sur un lecteur vidéo collant à gauche et huit onglets à droite).

---

## 1. Ce que fait ClipRAG

| Onglet | Ce que l'on obtient |
|---|---|
| 📝 **Texte** | On décrit une scène en une phrase ; SigLIP2 compare le texte aux frames et renvoie les meilleures, avec badge de score, segment début–fin et frise chronologique de **tous** les scores. |
| 🖼️ **Image** | On dépose une image ; verdict **OUI / PROCHE / NON** (seuils réglables) puis les frames ressemblantes. |
| 🎙️ **Voix** | On dicte la question au micro : Whisper la transcrit, puis la recherche par texte s'applique. |
| 💬 **Paroles** | On cherche **ce qui est DIT** (transcription Whisper indexée dans une 2ᵉ collection), avec option de fusion visuel + audio. |
| 🎞️ **Scènes** | Détection des changements de plan (histogrammes HSV), frise cliquable, indexation adaptative « une frame clé par scène ». |
| 🤖 **Assistant** | Un modèle de vision rédige une réponse en français à partir des meilleures frames, **en citant les timecodes** (mode dégradé propre sans clé API). |
| 📊 **Évaluation** | Recall@k, MRR et précision temporelle sur un jeu de test JSON, avec comparaison de moteurs et graphique. |
| 🕘 **Historique** | Journal des recherches de la session, favoris notés, exports CSV / JSON / Markdown. |

Autour de ces onglets : **lecteur vidéo collant** (reste visible pendant le
défilement), cartes de résultat avec `▶ Lire` / `⭐ Favori` / `✂ Extrait`,
export CSV/JSON/rapport, extrait MP4 avec son, mode bilingue FR/EN, thème clair
ou sombre, et **mode bibliothèque** (une collection Chroma par vidéo).

---

## 2. Installation

Prérequis : [uv](https://docs.astral.sh/uv/) et Python 3.13 (géré par uv).

```bash
git clone <dépôt> ClipRAG && cd ClipRAG
uv sync            # installe les dépendances (dont torch CPU, transformers, PyAV)
```

Les modèles sont téléchargés **au premier usage** puis mis en cache par
Hugging Face :

| Modèle | Taille | Rôle | Variable pour changer |
|---|---|---|---|
| `ViT-B-16-SigLIP2` (webli) | ~1,5 Go | images ↔ textes (768 dim) | — (constante `siglip_utils.SIGLIP_MODEL`) |
| `openai/whisper-tiny` | ~75 Mo | transcription audio | `CLIPRAG_WHISPER_MODEL=openai/whisper-small` |
| `all-MiniLM-L6-v2` | ~90 Mo | embeddings texte des paroles | `CLIPRAG_TEXT_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| modèle de vision Anthropic | — *(API)* | réponse rédigée (onglet Assistant) | `CLIPRAG_MODEL=claude-sonnet-5-5` |

Variables d'environnement utiles :

```bash
# Linux / macOS
export ANTHROPIC_API_KEY="sk-ant-..."       # active l'onglet Assistant (facultatif)
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="sk-ant-..."
```

Sans `ANTHROPIC_API_KEY`, **tout fonctionne sauf la réponse rédigée** : l'onglet
Assistant affiche une explication et les frames trouvées.

---

## 3. Lancement

```bash
uv run streamlit run app.py     # lancement classique
./lancer.bat                    # Windows : vérifie uv, ouvre le navigateur
uv run cliprag                  # raccourci équivalent (voir pyproject.toml)
```

Puis, dans la barre latérale :
1. **Charger une vidéo** (MP4, MOV, AVI, MKV, WEBM) → elle est copiée dans
   `data/videos/`, l'index précédent est vidé ;
2. cliquer **🔄 Indexer la vidéo** (indexation en tâche de fond, annulable,
   avec temps restant estimé) ;
3. poser une question dans l'onglet Texte.

> Le fichier `.streamlit/config.toml` (thème, `showErrorDetails = "none"`) n'est
> lu qu'au **démarrage** : après modification, relancer Streamlit.

---

## 4. Architecture

```
ClipRAG/
├── app.py                  # point d'entrée Streamlit : set_page_config, en-tête, onglets
├── lancer.bat              # lancement Windows (vérifie uv, UTF-8, cd dans le dossier)
├── pyproject.toml          # dépendances + script « cliprag »
├── .streamlit/config.toml  # thème ClipRAG, aucun traceback dans l'UI
│
├── siglip_utils.py         # load_siglip_model, embed_images, embed_image, embed_text
├── video_indexer.py        # base Chroma, mmss, index_video (reprise, plan, collection)
├── video_retriever.py      # _chercher (filtre où), search_images, search_similar_images,
│                           # scores_toutes_frames
├── whisper_utils.py        # lire_audio (PyAV 16 kHz), transcrire (fenêtres 30 s)
├── transcript_indexer.py   # collection video_transcript, embed_textes, chercher_paroles,
│                           # recherche_audio_visuel
├── scene_detector.py       # detecter_scenes (HSV), plan_indexation
├── reranker.py             # fusion_rrf, regrouper_en_segments, recherche_hybride
├── rag_answer.py           # repondre() via httpx + mode dégradé
├── export_utils.py         # CSV/JSON, extraire_extrait (PyAV), rapport Markdown/PDF
├── history.py              # journal de session + favoris notés
├── evaluation.py           # Recall@k, MRR, précision temporelle, comparaison
├── library.py              # une collection Chroma par vidéo (mode multi-vidéos)
├── index_jobs.py           # indexation en thread, annulation, ETA
│
├── ui/
│   ├── theme.py            # palette, contraste WCAG, CSS (clair/sombre)
│   ├── branding.py         # logo SVG (clap + loupe), slogan, favicon
│   ├── i18n.py             # 134 clés FR/EN
│   ├── components.py       # cartes, badges, lecteur collant, frise, export, jobs
│   ├── tabs.py             # 8 onglets (1 onglet = 1 fonction)
│   ├── sidebar.py          # état vidéo, réglages, bibliothèque, langue, thème
│   └── eval_page.py        # page d'évaluation (tableau + graphique)
│
├── tests/                  # 8 suites exécutables (voir §7)
├── docs/PLAN.md            # plan d'implémentation validé
├── docs/RECAPITULATIF.md   # fichier / rôle / fonctions
└── data/
    ├── videos/             # vidéos sources
    ├── frames/             # frames extraites (+ sous-dossiers par vidéo en mode bibliothèque)
    ├── chroma_db/          # base vectorielle persistante
    ├── transcripts/        # transcriptions mises en cache (JSON)
    ├── exports/            # CSV, JSON, rapports, extraits MP4
    └── eval/jeu.json       # jeu de test d'évaluation
```

**Pipeline visuel**

```
vidéo ──OpenCV (grab/retrieve)──► frames JPEG (≤640 px)
      ──SigLIP2──► vecteurs 768 dim normalisés ──► Chroma (cosinus, collection video_frames)
question texte/image ──SigLIP2──► 1 vecteur ──► top-k frames ──► segments (RRF + fenêtre)
```

**Pipeline paroles**

```
vidéo ──PyAV──► audio mono 16 kHz ──Whisper (30 s)──► segments datés
      ──MiniLM (pooling moyen)──► vecteurs 384 dim ──► Chroma (collection video_transcript)
```

**Recherche hybride** : les rangs du visuel et des paroles sont fusionnés par RRF
(`Σ 1/(60 + rang)`), ce qui évite de comparer des similarités d'échelles
différentes, puis regroupés en segments de ±5 s.

---

## 5. Commandes utiles (chaque module s'exécute seul)

```bash
uv run python video_indexer.py            # indexer la vidéo courante (mode une vidéo)
uv run python video_retriever.py          # recherche de démonstration
uv run python scene_detector.py [seuil]   # détection de plans + plan d'indexation
uv run python reranker.py "question"      # fusion RRF + segments
uv run python transcript_indexer.py       # transcrire et indexer les paroles
uv run python whisper_utils.py <vidéo>    # transcription seule
uv run python rag_answer.py "question"    # réponse LLM (ou mode dégradé)
uv run python export_utils.py             # CSV/JSON/Markdown + extrait MP4
uv run python history.py                  # journal + favoris (démo)
uv run python evaluation.py --init        # créer data/eval/jeu.json
uv run python evaluation.py --comparer    # visuel vs paroles vs hybride
uv run python library.py --list | --index <vidéo> | --query "texte"
uv run python index_jobs.py --demo        # indexation en thread + annulation
uv run python -m ui.theme                 # palette + contrastes WCAG
uv run python -m ui.branding              # logo, slogan, favicon
uv run python -m ui.i18n                  # vérifie que FR et EN ont les mêmes clés
```

---

## 6. Choix techniques (et pourquoi)

- **SigLIP2 plutôt qu'un modèle image-only** : un seul espace vectoriel pour le
  texte et l'image, donc la même collection sert aux deux recherches.
- **Distance cosinus** dans Chroma (`space="cosine"`) : les vecteurs sont
  normalisés, la similarité se lit directement (`similarité = 1 − distance`).
  Attention : `langchain-chroma` nomme cela « relevance score » alors que c'est
  une **distance** (vérifié dans le code de la version 1.2.0).
- **Reprise d'indexation** : les IDs Chroma sont les noms de fichiers frames, une
  indexation interrompue reprend sans doublon.
- **RRF** plutôt qu'une moyenne pondérée : aucune normalisation à calibrer entre
  des scores de modalités différentes.
- **Segments** : regrouper les frames proches évite d'afficher quatre fois la
  même image ; l'ancrage sur le début du segment garantit un segment ≤ fenêtre.
- **Moins de dépendances** : `httpx` (déjà là) au lieu du SDK `anthropic` ;
  `transformers` + pooling moyen au lieu de `sentence-transformers` ; PyAV
  (obligatoire pour l'audio, absent du système) est la seule addition lourde.
- **Accessibilité** : les couleurs de score ont été recalculées pour respecter
  le contraste AA ≥ 4,5 avec du texte blanc (vert `#15803D`, orange `#C2410C`),
  et chaque badge porte **aussi** un libellé écrit.

---

## 7. Tests

```bash
uv run python tests/test_correctifs.py    # robustesse (reprise, cap.release, chemins)
uv run python tests/test_ui_logic.py      # i18n, scores, segments, correctif « ▶ Lire »
uv run python tests/test_history.py       # journal, favoris, exports
uv run python tests/test_paroles.py       # audio 16 kHz, marqueurs Whisper, filtre vidéo
uv run python tests/test_evaluation.py    # Recall@k, MRR, précision (calculs à la main)
uv run python tests/test_library.py       # collections par vidéo, sélection sans effacement
uv run python tests/test_index_jobs.py    # ETA, garde-fou, annulation, filtre temporel
uv run python tests/test_ui_b4b5.py       # contrastes, frise complète, suggestions
```

Ils écrivent peu de choses et **restaurent l'état** (mode bibliothèque, vidéo
courante). Compter ~30 s par suite (chargement des modèles à chaque processus).

---

## 8. Limites connues

1. **Extraits vidéo** : un MP4 ne peut démarrer qu'à une **image clé** ; sans
   réencodage, `✂ Extrait` commence à la clé précédente (l'interface affiche le
   début réel). Sur une vidéo à clés rares, l'extrait est plus long que ±N s.
2. **Whisper `tiny`** : rapide mais approximatif (« isper », « audiou »). Passer
   à `whisper-small` améliore nettement, au prix de ~460 Mo et d'un temps CPU
   plus long.
3. **Embeddings des paroles** : le modèle par défaut (`all-MiniLM-L6-v2`) est
   **anglophone**. Pour du français ou de l'arabe, définir
   `CLIPRAG_TEXT_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   **puis réindexer les paroles** (la collection mémorise le modèle utilisé).
4. **Une seule vidéo par défaut** : le mode historique vide l'index quand on
   change de vidéo. Le mode **bibliothèque** (`library.py`) donne une collection
   par vidéo, mais les onglets Scènes / Paroles / Assistant travaillent sur la
   vidéo **courante**.
5. **Assistant** : nécessite une clé API et un accès réseau ; 5 frames maximum,
   redimensionnées à 640 px. Les citations sont extraites du texte
   (`[MM:SS]`) : un modèle peut citer un moment approchant.
6. **Détection de scènes** : un seuil unique (0,35) convient à la plupart des
   vidéos, mais un zoom lent ou un éclairage qui change progressivement peut
   produire des coupes en trop (ou manquer une coupe très douce).
7. **Évaluation** : `data/eval/jeu.json` est un **modèle** ; les timestamps
   attendus doivent être adaptés à la vidéo indexée, sinon les métriques ne
   veulent rien dire. La comparaison porte sur des moteurs et sur *k* /
   tolérance — comparer deux valeurs d'`INTERVALLE` exige de **réindexer**.
8. **Ressources** : tout tourne sur CPU (torch CPU, SigLIP2 ~1,5 Go en cache,
   MiniLM ~90 Mo, Whisper tiny ~75 Mo). L'indexation d'une vidéo d'une minute
   prend quelques dizaines de secondes ; une longue vidéo peut être longue.
9. **Filtre temporel** : Chroma n'accepte qu'un opérateur par expression, d'où
   la forme `{"$and": [{"timestamp": {"$gte": …}}, {"timestamp": {"$lte": …}}]}`.
10. **Bibliothèque** : le nom de collection dérive du **chemin absolu** de la
    vidéo ; déplacer un fichier crée donc une nouvelle collection (l'ancienne
    doit être supprimée avec `library.py`).

---

## 9. Récapitulatif

Le détail fichier / rôle / fonctions est dans
[`docs/RECAPITULATIF.md`](docs/RECAPITULATIF.md) ; le plan d'implémentation
étape par étape dans [`docs/PLAN.md`](docs/PLAN.md).

---

*ClipRAG — atelier ESSAT Gabès. Recherche : SigLIP2 (ViT-B-16-SigLIP2, webli) +
Chroma (cosinus) + Whisper + MiniLM, interface Streamlit.*
