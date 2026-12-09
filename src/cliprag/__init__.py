"""ClipRAG — lanceur en ligne de commande.

Le fichier était vide alors que `pyproject.toml` déclarait déjà
`cliprag = "cliprag:main"` : `uv build` et `uv run cliprag` échouaient. On
fournit donc le `main` attendu, qui se contente de lancer Streamlit sur
`app.py` (comme `lancer.bat`), avec deux options de diagnostic pratiques.

  uv run cliprag               -> démarre l'application (http://localhost:8501)
  uv run cliprag --check       -> vérifie l'installation sans rien lancer
  uv run cliprag --version     -> affiche la version
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

__version__ = "0.1.0"
RACINE = Path(__file__).resolve().parents[2]  # racine du projet (…/ClipRAG)
APP = RACINE / "app.py"


def _verifier() -> int:
    """Contrôle rapide : fichiers indispensables, dossiers de données, modèles attendus."""
    print(f"ClipRAG {__version__}")
    print(f"Dossier      : {RACINE}")
    print(f"app.py       : {'présent' if APP.exists() else 'MANQUANT'}")
    for nom in ("siglip_utils.py", "video_indexer.py", "video_retriever.py", "ui"):
        chemin = RACINE / nom
        print(f"{nom:<22}: {'présent' if chemin.exists() else 'MANQUANT'}")
    videos = RACINE / "data" / "videos"
    nb_videos = len(list(videos.glob("*"))) if videos.exists() else 0
    print(f"data/videos  : {nb_videos} fichier(s)")
    try:  # les dépendances lourdes sont optionnelles pour ce diagnostic
        import chromadb  # noqa: F401
        import streamlit  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        print(f"Dépendances : MANQUANTES ({e}) -> lancez « uv sync »")
        return 1
    import os

    print(f"ANTHROPIC_API_KEY : {'définie' if os.environ.get('ANTHROPIC_API_KEY') else 'absente (Assistant en mode dégradé)'}")
    print("Installation : OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée du script `cliprag` (déclaré dans pyproject.toml)."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--version" in arguments:
        print(__version__)
        return 0
    if "--check" in arguments:
        return _verifier()
    if not APP.exists():
        print(f"ERREUR : app.py introuvable dans {RACINE}", file=sys.stderr)
        return 1
    # On laisse Streamlit gérer ses propres arguments (--server.port, etc.)
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP), *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
