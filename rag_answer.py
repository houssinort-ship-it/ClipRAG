"""RÉPONSE GÉNÉRÉE (le « G » de RAG) — ClipRAG répond en français, sources à l'appui.

On envoie à un modèle de vision les meilleures frames trouvées ET la question.
Le modèle rédige une réponse en citant les moments ([00:12]) ; ClipRAG renvoie
ensuite ces timestamps pour que le lecteur puisse sauter au bon endroit.

Points importants :
- la clé est lue dans la variable d'environnement ANTHROPIC_API_KEY, jamais en dur ;
- aucune dépendance ajoutée : `httpx` (déjà présent) suffit pour appeler l'API ;
- les images sont redimensionnées (≤ 640 px) et limitées à 5 pour maîtriser le
  coût et la taille de la requête ;
- **mode dégradé** : sans clé, `repondre()` renvoie une explication claire au
  lieu de planter — l'application reste utilisable ;
- un `client` injectable permet de tester sans réseau ni clé.

Lancement :
    uv run python rag_answer.py                 (démo hors ligne, client factice)
    uv run python rag_answer.py "ta question"   (appel réel si la clé est définie)
"""
from __future__ import annotations

import base64
import io
import os
import re
import sys
from pathlib import Path

MAX_FRAMES = 5  # au-delà, le coût augmente sans gain visible
TAILLE_MAX = 640  # côté maximal des images envoyées (pixels)
MAX_TOKENS = 800
VERSION_API = "2023-06-01"
URL_API = "https://api.anthropic.com/v1/messages"
MODELE = os.environ.get("CLIPRAG_MODEL", "claude-sonnet-5-5")

MESSAGE_DEGRADE = {
    "fr": (
        "La réponse rédigée par le modèle n'est pas disponible : la variable "
        "d'environnement ANTHROPIC_API_KEY n'est pas définie. Les frames "
        "ci-dessous restent la meilleure réponse de ClipRAG. Pour activer "
        "l'assistant : définis la clé puis relance l'application."
    ),
    "en": (
        "The written answer is unavailable: the ANTHROPIC_API_KEY environment "
        "variable is not set. The frames below remain ClipRAG's best answer. "
        "To enable the assistant, set the key and restart the application."
    ),
}

CONSIGNE = {
    "fr": (
        "Tu es ClipRAG, un assistant qui répond à partir d'images extraites "
        "d'une vidéo. Réponds en français, en 3 à 6 phrases, de façon concrète. "
        "Cite les moments pertinents sous la forme [MM:SS] en reprenant les "
        "timecodes fournis. Si les images ne permettent pas de répondre, dis-le "
        "clairement et propose une autre question. Ne parle pas du format de "
        "l'échange, ne décris pas les images une par une."
    ),
    "en": (
        "You are ClipRAG, an assistant answering from frames extracted from a "
        "video. Answer in English in 3 to 6 concrete sentences. Cite the "
        "relevant moments as [MM:SS] using the provided timecodes. If the "
        "frames do not allow an answer, say so and suggest another question."
    ),
}


# --------------------------------------------------------------------------- #
# Clé et disponibilité
# --------------------------------------------------------------------------- #
def cle_api() -> str | None:
    """Clé lue dans l'environnement (jamais écrite dans le code ni dans un fichier)."""
    valeur = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return valeur or None


def disponible() -> bool:
    """Vrai si une clé est présente (l'appel peut donc être tenté)."""
    return cle_api() is not None


def modele() -> str:
    """Modèle utilisé (surchargeable par CLIPRAG_MODEL)."""
    return os.environ.get("CLIPRAG_MODEL", MODELE)


# --------------------------------------------------------------------------- #
# Préparation des images
# --------------------------------------------------------------------------- #
def preparer_images(
    resultats: list[dict], max_frames: int = MAX_FRAMES, taille_max: int = TAILLE_MAX
) -> list[dict]:
    """Frames -> [{media_type, data, timestamp}] prêtes pour l'API.

    Chaque image est ouverte, convertie en RGB, réduite à `taille_max` pixels de
    côté, puis encodée en JPEG (qualité 80) et en base64 : bien plus léger qu'un
    PNG pour une photo, sans perte visible à cette taille.
    """
    from PIL import Image

    images: list[dict] = []
    for r in [dict(x) for x in resultats[:max_frames]]:
        chemin = Path(str(r.get("chemin", "")))
        if not chemin.exists():
            continue
        try:
            with Image.open(chemin) as img:
                img = img.convert("RGB")
                img.thumbnail((taille_max, taille_max))  # conserve les proportions
                tampon = io.BytesIO()
                img.save(tampon, format="JPEG", quality=80, optimize=True)
        except OSError:  # image illisible : on passe simplement à la suivante
            continue
        images.append(
            {
                "media_type": "image/jpeg",
                "data": base64.b64encode(tampon.getvalue()).decode("ascii"),
                "timestamp": round(float(r["timestamp"]), 2),
            }
        )
    return images


def construire_requete(
    question: str,
    resultats: list[dict],
    langue: str = "fr",
    max_tokens: int = MAX_TOKENS,
) -> dict:
    """Corps JSON de la requête Messages (texte + images)."""
    from video_indexer import mmss

    langue = "en" if langue.lower().startswith("en") else "fr"
    images = preparer_images(resultats)
    liste = "\n".join(
        f"- image {i} : {mmss(img['timestamp'])}" for i, img in enumerate(images, start=1)
    )
    texte = (
        f"{CONSIGNE[langue]}\n\nQuestion : {question.strip()}\n\n"
        f"Frames disponibles (dans l'ordre d'envoi) :\n{liste}"
    )
    contenu: list[dict] = [{"type": "text", "text": texte}]
    for img in images:
        contenu.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img["media_type"],
                    "data": img["data"],
                },
            }
        )
    return {
        "model": modele(),
        "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": contenu}],
    }


# --------------------------------------------------------------------------- #
# Appel HTTP (httpx : aucune dépendance supplémentaire)
# --------------------------------------------------------------------------- #
def _message_erreur(reponse, langue: str = "fr") -> str:
    """Traduit une erreur HTTP en message utilisateur en français."""
    try:
        detail = reponse.json().get("error", {}).get("message", "")
    except Exception:
        detail = (reponse.text or "")[:200]
    if reponse.status_code == 401:
        return "Clé API refusée (401) : vérifie ANTHROPIC_API_KEY."
    if reponse.status_code == 404:
        return (
            f"Modèle introuvable (404) : « {modele()} ». "
            "Définis CLIPRAG_MODEL avec un modèle disponible."
        )
    if reponse.status_code == 429:
        return "Trop de requêtes (429) : attends quelques secondes et réessaie."
    return f"Erreur API ({reponse.status_code}) : {detail}"


def _appel_http(charge: dict, cle: str, timeout: float = 90.0) -> dict:
    """POST sur /v1/messages. Lève RuntimeError avec un message lisible en cas d'erreur."""
    import httpx

    entetes = {
        "x-api-key": cle,
        "anthropic-version": VERSION_API,
        "content-type": "application/json",
    }
    with httpx.Client(timeout=timeout) as client:
        reponse = client.post(URL_API, headers=entetes, json=charge)
    if reponse.status_code >= 400:
        raise RuntimeError(_message_erreur(reponse))
    return reponse.json()


def _texte_de_reponse(reponse: dict) -> str:
    """Concatène les blocs texte de la réponse (ignore les autres types)."""
    blocs = reponse.get("content", []) if isinstance(reponse, dict) else []
    morceaux = [b.get("text", "") for b in blocs if b.get("type") == "text"]
    return "\n".join(m.strip() for m in morceaux if m).strip()


def _sources(texte: str, timestamps: list[float]) -> list[float]:
    """Timestamps cités dans la réponse ([MM:SS]) + ceux réellement envoyés."""
    cites: list[float] = []
    for minutes, secondes in re.findall(r"\[(\d{1,3}):(\d{2})\]", texte):
        valeur = int(minutes) * 60 + int(secondes)
        if valeur not in cites:
            cites.append(float(valeur))
    for t in timestamps:  # on garde aussi les frames envoyées (utile au lecteur)
        if t not in cites:
            cites.append(t)
    return sorted({float(t) for t in cites})


# --------------------------------------------------------------------------- #
# Fonction publique
# --------------------------------------------------------------------------- #
def repondre(
    question: str,
    resultats: list[dict],
    langue: str = "fr",
    client=None,
    max_tokens: int = MAX_TOKENS,
) -> dict:
    """Question + frames -> {texte, sources, mode, modele, erreur}.

    `client` : callable(charge: dict) -> dict de réponse. Sert aux tests hors
    ligne (aucune clé, aucun réseau). Par défaut, l'API Anthropic est appelée.

    `mode` vaut :
      - "llm" : réponse rédigée par le modèle ;
      - "degrade" : pas de clé (ou pas de frame exploitable) -> explication ;
      - "erreur" : l'appel a échoué (réseau, quota, modèle inconnu).
    """
    question = (question or "").strip()
    langue = "en" if langue.lower().startswith("en") else "fr"
    resultats = list(resultats or [])
    timestamps = [round(float(r["timestamp"]), 2) for r in resultats[:MAX_FRAMES]]

    if not question:
        return {
            "texte": "Pose une question pour obtenir une réponse rédigée.",
            "sources": timestamps,
            "mode": "erreur",
            "modele": None,
            "erreur": "question vide",
        }

    if not resultats:
        return {
            "texte": "Aucune frame n'a été trouvée : impossible de répondre.",
            "sources": [],
            "mode": "degrade",
            "modele": None,
            "erreur": "aucun résultat",
        }

    if client is None and not disponible():
        return {
            "texte": MESSAGE_DEGRADE[langue],
            "sources": timestamps,
            "mode": "degrade",
            "modele": None,
            "erreur": "ANTHROPIC_API_KEY absente",
        }

    charge = construire_requete(question, resultats, langue, max_tokens=max_tokens)
    try:
        reponse = client(charge) if client is not None else _appel_http(charge, cle_api())
        texte = _texte_de_reponse(reponse)
    except Exception as e:  # réseau, quota, modèle inconnu : message clair
        return {
            "texte": f"Réponse indisponible : {e}",
            "sources": timestamps,
            "mode": "erreur",
            "modele": modele(),
            "erreur": str(e),
        }

    return {
        "texte": texte or "(réponse vide)",
        "sources": _sources(texte, timestamps),
        "mode": "llm",
        "modele": charge["model"],
        "erreur": None,
        "nb_frames": len(charge["messages"][0]["content"]) - 1,
    }


if __name__ == "__main__":
    import json

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question = sys.argv[1] if len(sys.argv) > 1 else "Que fait le technicien sur la machine ?"

    # On fabrique deux fausses frames à partir des images déjà indexées.
    from video_indexer import FRAMES_DIR

    fichiers = sorted(FRAMES_DIR.glob("*.jpg"))[:2]
    if not fichiers:
        raise SystemExit("Aucune frame indexée : lance video_indexer.py d'abord.")
    resultats = [
        {"image": f.name, "timestamp": float(i * 5), "chemin": str(f), "distance": 0.1}
        for i, f in enumerate(fichiers)
    ]

    images = preparer_images(resultats)
    print(f"{len(images)} image(s) préparée(s) :")
    for img in images:
        print(f"  t={img['timestamp']:>5.1f}s  media={img['media_type']}  base64={len(img['data'])} caractères")

    # 1) Mode dégradé (aucune clé) ou appel réel
    resultat = repondre(question, resultats)
    print(f"\nmode : {resultat['mode']} | modele : {resultat['modele']}")
    print("texte :", resultat["texte"][:160].replace("\n", " "), "...")
    print("sources :", resultat["sources"])
    if resultat["mode"] == "erreur":
        print("erreur :", resultat["erreur"])

    # 2) Client factice : vérifie toute la chaîne sans réseau
    def faux_client(charge: dict) -> dict:
        contenu = charge["messages"][0]["content"]
        assert contenu[0]["type"] == "text" and "Question" in contenu[0]["text"]
        assert all(bloc["type"] == "image" for bloc in contenu[1:])
        assert charge["max_tokens"] == MAX_TOKENS
        return {
            "content": [
                {
                    "type": "text",
                    "text": "Le technicien inspecte la machine vers [00:05], "
                    "puis remplace le filtre vers [00:10].",
                }
            ]
        }

    simule = repondre(question, resultats, client=faux_client)
    assert simule["mode"] == "llm", simule
    # sources = moments CITÉS dans la réponse + frames envoyées
    assert 5.0 in simule["sources"] and 10.0 in simule["sources"], simule["sources"]
    print("\nclient factice :", json.dumps(
        {"mode": simule["mode"], "sources": simule["sources"], "frames": simule["nb_frames"]},
        ensure_ascii=False,
    ))
    print("texte simulé :", simule["texte"])
