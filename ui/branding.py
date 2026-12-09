"""MARQUE ClipRAG — nom, slogan, logo SVG dessiné en Python, favicon.

Logo = une planche de clap de cinéma + une loupe : « on cherche dans la vidéo ».
Aucun fichier image n'est nécessaire : le SVG est une chaîne de caractères,
affichable avec st.markdown(..., unsafe_allow_html=True). Si le fichier
assets/favicon.png existe, il remplace l'emoji 🎬 comme favicon.

Lancement : uv run python -m ui.branding
"""
from __future__ import annotations

from pathlib import Path

from ui.theme import ACCENT, PRIMAIRE, TEXTE_CLAIR

NOM = "ClipRAG"  # écriture officielle : C + RAG, sans espace
TITRE_FR = "🎬 ClipRAG : retrouve l'instant exact"
TITRE_EN = "🎬 ClipRAG: find the exact moment"
SLOGAN = "Pose une question, saute au bon moment."
SLOGAN_EN = "Ask a question, jump to the right moment."

ROOT = Path(__file__).resolve().parent.parent  # dossier du projet
FAVICON_PNG = ROOT / "assets" / "favicon.png"


def slogan(langue: str = "fr") -> str:
    """Slogan dans la langue demandée (« en » = anglais, tout le reste = français)."""
    return SLOGAN_EN if langue.lower().startswith("en") else SLOGAN


def titre(langue: str = "fr") -> str:
    return TITRE_EN if langue.lower().startswith("en") else TITRE_FR


def logo_svg(taille: int = 44, fond: str = "#FFFFFF") -> str:
    """Logo ClipRAG en SVG inline : clap (accent) + loupe (fond clair).

    `fond` est la couleur du trait de la loupe : blanc sur fond sombre,
    blanc aussi sur le violet du corps du clap.
    """
    return f"""<svg class="clipr-logo" xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 64 64" width="{taille}" height="{taille}"
     role="img" aria-label="Logo {NOM} : clap de cinéma et loupe">
  <!-- planche du clap, légèrement inclinée -->
  <rect x="7" y="12" width="46" height="12" rx="3" fill="{ACCENT}"
        transform="rotate(-6 30 18)"/>
  <g stroke="{fond}" stroke-width="2.4" opacity="0.9" transform="rotate(-6 30 18)">
    <line x1="15" y1="11" x2="21" y2="23"/>
    <line x1="27" y1="11" x2="33" y2="23"/>
    <line x1="39" y1="11" x2="45" y2="23"/>
  </g>
  <!-- corps du clap -->
  <rect x="4" y="25" width="47" height="32" rx="7" fill="{PRIMAIRE}"/>
  <!-- loupe : verre + manche -->
  <circle cx="39" cy="41" r="11" fill="{fond}" opacity="0.16"/>
  <circle cx="39" cy="41" r="11" fill="none" stroke="{fond}" stroke-width="3.6"/>
  <line x1="47" y1="49" x2="56" y2="58" stroke="{fond}" stroke-width="5"
        stroke-linecap="round"/>
</svg>"""


def entete_html(langue: str = "fr", taille: int = 44) -> str:
    """Bloc HTML d'en-tête : logo + nom + slogan (réutilisé par les pages ui/)."""
    return f"""<div class="clipr-entete">
  {logo_svg(taille)}
  <div>
    <h1>{titre(langue).replace("🎬 ", "")}</h1>
    <p class="clipr-slogan">{slogan(langue)}</p>
  </div>
</div>"""


def favicon() -> str:
    """Emoji 🎬 par défaut, assets/favicon.png s'il existe (chemin en str)."""
    if FAVICON_PNG.exists():
        return str(FAVICON_PNG)
    return "🎬"


def couleur_texte() -> str:
    """Couleur de texte du thème clair (raccourci pour les composants)."""
    return TEXTE_CLAIR


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows
    print("Nom       :", NOM)
    print("Titre     :", titre("fr"))
    print("Slogan FR :", slogan("fr"))
    print("Slogan EN :", slogan("en"))
    print("Favicon   :", favicon())
    svg = logo_svg()
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>"), "SVG invalide"
    print(f"Logo SVG  : {len(svg)} caractères, fermé correctement")
    print("En-tête   :", len(entete_html()), "caractères")
