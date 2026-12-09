"""THÈME ClipRAG — palette, couleurs de score et feuille de style de l'interface.

Ce module n'importe PAS Streamlit : il ne produit que des constantes et une
chaîne de caractères CSS, donc il se teste seul en ligne de commande.

Lancement : uv run python -m ui.theme
"""
from __future__ import annotations

# --- Palette (une couleur principale, une couleur d'accent, trois couleurs de score)
PRIMAIRE = "#7C3AED"  # violet « cinéma » : titres, boutons principaux
PRIMAIRE_PALE = "#EDE9FE"  # fonds doux (badges, survols)
ACCENT = "#F5B22D"  # jaune clap : logo, mises en avant
FOND_CLAIR, FOND_SOMBRE = "#FFFFFF", "#0B1020"
SURFACE_CLAIR, SURFACE_SOMBRE = "#F7F5FF", "#151A2E"
TEXTE_CLAIR, TEXTE_SOMBRE = "#111827", "#E5E7EB"

# Couleurs de score : vert = fort, orange = moyen, rouge = faible.
# On les accompagne TOUJOURS d'un libellé écrit (accessibilité : pas
# d'information portée uniquement par la couleur).
# Couleurs de score choisies pour respecter le contraste AA (≥ 4,5) avec du
# texte blanc : #16A34A ne donnait que 3,3 et #EA580C 3,56 (vérifié par
# contraste() ci-dessous). Un badge doit rester lisible, pas seulement joli.
VERT, ORANGE, ROUGE = "#15803D", "#C2410C", "#DC2626"
SEUIL_BON, SEUIL_MOYEN = 0.82, 0.70  # similitude cosinus (0..1)

# Rayons et espacements partagés par les composants
RAYON = "14px"
POLICE_TITRE = "'Segoe UI', 'Inter', system-ui, sans-serif"


def couleur_score(
    similarite: float, seuil_bon: float = SEUIL_BON, seuil_moyen: float = SEUIL_MOYEN
) -> tuple[str, str]:
    """Similarité 0..1 -> (couleur, libellé).

    Le libellé (« fort », « moyen », « faible ») double la couleur : un
    daltonien ou un écran en niveaux de gris garde l'information.
    """
    if similarite >= seuil_bon:
        return VERT, "fort"
    if similarite >= seuil_moyen:
        return ORANGE, "moyen"
    return ROUGE, "faible"


def _luminance(couleur: str) -> float:
    """Luminance relative WCAG d'une couleur #RRGGBB."""
    hexa = couleur.lstrip("#")
    composantes = [int(hexa[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lineaire = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in composantes]
    return 0.2126 * lineaire[0] + 0.7152 * lineaire[1] + 0.0722 * lineaire[2]


def contraste(avant: str, arriere: str) -> float:
    """Ratio de contraste WCAG entre deux couleurs (4,5 = minimum AA pour du texte)."""
    clair, sombre = sorted((_luminance(avant), _luminance(arriere)), reverse=True)
    return round((clair + 0.05) / (sombre + 0.05), 2)


def css(mode: str = "clair") -> str:
    """Feuille de style ClipRAG pour le mode « clair » ou « sombre ».

    Streamlit 1.68 ajoute la classe `st-key-<cle>` aux conteneurs créés avec
    st.container(key=...) : c'est ainsi que le lecteur vidéo devient « collant ».
    """
    sombre = mode == "sombre"
    fond = FOND_SOMBRE if sombre else FOND_CLAIR
    surface = SURFACE_SOMBRE if sombre else SURFACE_CLAIR
    texte = TEXTE_SOMBRE if sombre else TEXTE_CLAIR
    bordure = "#2A3150" if sombre else "#E7E2FB"

    return f"""<style>
:root {{
  --clipr-primaire: {PRIMAIRE};
  --clipr-primaire-pale: {PRIMAIRE_PALE};
  --clipr-accent: {ACCENT};
  --clipr-fond: {fond};
  --clipr-surface: {surface};
  --clipr-texte: {texte};
  --clipr-bordure: {bordure};
  --clipr-rayon: {RAYON};
  --clipr-vert: {VERT};
  --clipr-orange: {ORANGE};
  --clipr-rouge: {ROUGE};
}}

/* --- En-tête de marque ---------------------------------------------------- */
.clipr-entete {{
  display: flex; align-items: center; gap: 0.9rem;
  padding: 0.4rem 0 0.2rem 0; border-bottom: 1px solid var(--clipr-bordure);
  margin-bottom: 0.6rem;
}}
.clipr-entete h1 {{
  font-family: {POLICE_TITRE}; font-size: 1.85rem; line-height: 1.1;
  margin: 0; color: var(--clipr-texte); letter-spacing: -0.5px;
}}
.clipr-entete h1 span {{ color: var(--clipr-primaire); }}
.clipr-slogan {{
  margin: 0; font-size: 0.95rem; color: var(--clipr-texte); opacity: 0.72;
}}
.clipr-logo {{ flex: 0 0 auto; }}

/* --- Cartes de résultat (utilisées à l'étape B3) -------------------------- */
.clipr-carte {{
  border: 1px solid var(--clipr-bordure); border-radius: var(--clipr-rayon);
  padding: 0.55rem 0.65rem 0.25rem 0.65rem; background: var(--clipr-surface);
  height: 100%;
}}
.clipr-carte img {{ border-radius: 10px; }}
.clipr-meta {{ font-size: 0.82rem; color: var(--clipr-texte); opacity: 0.7; }}

/* --- Badge de score : couleur + texte ------------------------------------ */
.clipr-badge {{
  display: inline-flex; align-items: center; gap: 0.35rem;
  padding: 0.12rem 0.5rem; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; color: #fff;
}}
.clipr-badge.fort {{ background: var(--clipr-vert); }}
.clipr-badge.moyen {{ background: var(--clipr-orange); }}
.clipr-badge.faible {{ background: var(--clipr-rouge); }}
.clipr-rang {{
  font-size: 0.75rem; font-weight: 700; color: var(--clipr-primaire);
  background: var(--clipr-primaire-pale); border-radius: 999px;
  padding: 0.1rem 0.45rem;
}}

/* --- Lecteur vidéo « collant » : il reste visible pendant le défilement --- */
/* Streamlit ajoute la classe st-key-<cle> a chaque st.container(key=...).
   Le selecteur [class*=...] couvre donc la cle par onglet. */
[class*="st-key-lecteur"] {{
  position: sticky; top: 0.5rem; z-index: 10;
  background: var(--clipr-fond); padding: 0.35rem;
  border-radius: var(--clipr-rayon);
}}

/* --- Retouches légères des composants Streamlit --------------------------- */
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
.stButton > button {{ border-radius: 10px; }}
.stButton > button[kind="primary"] {{ background: var(--clipr-primaire); border-color: var(--clipr-primaire); }}
div[data-testid="stMetricValue"] {{ color: var(--clipr-primaire); }}
@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>"""


if __name__ == "__main__":
    import sys

    from ui.branding import SLOGAN, logo_svg

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows
    print("Palette ClipRAG :", PRIMAIRE, ACCENT, VERT, ORANGE, ROUGE)
    for s in (0.91, 0.78, 0.52):
        couleur, libelle = couleur_score(s)
        print(f"  similarité {s:.2f} -> {libelle:6} {couleur}")
    feuille = css()
    print(f"CSS généré : {len(feuille)} caractères, {feuille.count('.clipr-')} règles ClipRAG")
    print(f"Logo SVG   : {len(logo_svg())} caractères")
    print("Slogan     :", SLOGAN)
    print()
    print("Contrastes WCAG (texte sur fond) :")
    for nom, avant, arriere in (
        ("blanc sur violet", "#FFFFFF", PRIMAIRE),
        ("blanc sur vert", "#FFFFFF", VERT),
        ("blanc sur orange", "#FFFFFF", ORANGE),
        ("blanc sur rouge", "#FFFFFF", ROUGE),
        ("texte clair sur fond clair", TEXTE_CLAIR, FOND_CLAIR),
        ("texte sombre sur fond sombre", TEXTE_SOMBRE, FOND_SOMBRE),
    ):
        ratio = contraste(avant, arriere)
        verdict = "AA OK" if ratio >= 4.5 else ("AA gros texte" if ratio >= 3 else "ÉCHEC")
        print(f"  {nom:<28} {ratio:>5}  {verdict}")
