"""EXPORT ET PARTAGE ClipRAG — CSV, JSON, extrait MP4 et rapport Markdown/PDF.

Trois besoins concrets d'un atelier :

1. **Sortir les résultats** pour les mettre dans un rapport ou un tableur
   (`vers_csv`, `vers_json`, `exporter`).
2. **Extraire un extrait vidéo** autour d'un moment trouvé, AVEC le son
   (`extraire_extrait`, PyAV). On ne réencode pas : on recopie les paquets
   audio/vidéo (stream copy), donc c'est rapide et sans perte.
3. **Produire un rapport** lisible (`vers_markdown`, `rapport_pdf`) avec
   l'en-tête ClipRAG, la question, les timestamps et les scores.

PDF : `fpdf2` est FACULTATIF. S'il n'est pas installé, `rapport_pdf` renvoie
None et le rapport Markdown reste disponible (aucun plantage).

Lancement : uv run python export_utils.py
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from pathlib import Path

from video_indexer import mmss, video_courante

ROOT = Path(__file__).resolve().parent
EXPORTS_DIR = ROOT / "data" / "exports"
NOM = "ClipRAG"
SLOGAN = "Pose une question, saute au bon moment."


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def dossier_exports() -> Path:
    """Crée data/exports/ au besoin et renvoie le chemin."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return EXPORTS_DIR


def _horodatage() -> str:
    """2026-12-08_16-04-12 : un nom de fichier triable et sans espaces."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _sim(r: dict) -> float:
    """Similarité cosinus d'un résultat (0..1)."""
    return 1.0 - float(r.get("distance", 1.0))


def _nom_fichier(prefixe: str, extension: str) -> Path:
    return dossier_exports() / f"{prefixe}_{_horodatage()}.{extension}"


# --------------------------------------------------------------------------- #
# 1. CSV / JSON
# --------------------------------------------------------------------------- #
def vers_csv(resultats: list[dict], question: str = "") -> str:
    """Résultats -> texte CSV (timestamp, timecode, similarité, distance, frame)."""
    tampon = io.StringIO()
    champs = ["rang", "timestamp", "timecode", "similarite", "distance", "image", "chemin", "question"]
    ecrivain = csv.DictWriter(tampon, fieldnames=champs)
    ecrivain.writeheader()
    for rang, r in enumerate(resultats, start=1):
        ecrivain.writerow(
            {
                "rang": rang,
                "timestamp": round(float(r["timestamp"]), 2),
                "timecode": mmss(float(r["timestamp"])),
                "similarite": round(_sim(r), 4),
                "distance": round(float(r.get("distance", 1.0)), 4),
                "image": r.get("image", ""),
                "chemin": r.get("chemin", ""),
                "question": question,
            }
        )
    return tampon.getvalue()


def vers_json(resultats: list[dict], question: str = "", video: str | Path | None = None) -> str:
    """Résultats -> texte JSON complet (question, vidéo, date, résultats)."""
    charge = {
        "application": NOM,
        "slogan": SLOGAN,
        "date": datetime.now().isoformat(timespec="seconds"),
        "video": str(video or video_courante()),
        "question": question,
        "resultats": [
            {
                "rang": rang,
                "timestamp": round(float(r["timestamp"]), 2),
                "timecode": mmss(float(r["timestamp"])),
                "similarite": round(_sim(r), 4),
                "distance": round(float(r.get("distance", 1.0)), 4),
                "image": r.get("image", ""),
                "chemin": r.get("chemin", ""),
            }
            for rang, r in enumerate(resultats, start=1)
        ],
    }
    return json.dumps(charge, ensure_ascii=False, indent=2)


def exporter(
    resultats: list[dict],
    question: str = "",
    formats: tuple[str, ...] = ("csv", "json", "md"),
    video: str | Path | None = None,
) -> dict[str, Path]:
    """Écrit les fichiers demandés dans data/exports/ et renvoie leurs chemins."""
    ecrits: dict[str, Path] = {}
    if not resultats:
        return ecrits
    if "csv" in formats:
        chemin = _nom_fichier("resultats", "csv")
        chemin.write_text(vers_csv(resultats, question), encoding="utf-8")
        ecrits["csv"] = chemin
    if "json" in formats:
        chemin = _nom_fichier("resultats", "json")
        chemin.write_text(vers_json(resultats, question, video), encoding="utf-8")
        ecrits["json"] = chemin
    if "md" in formats:
        chemin = _nom_fichier("rapport", "md")
        chemin.write_text(vers_markdown(question, resultats, video), encoding="utf-8")
        ecrits["md"] = chemin
    return ecrits


# --------------------------------------------------------------------------- #
# 2. Extrait vidéo (PyAV, avec le son)
# --------------------------------------------------------------------------- #
def _extraire_repli_cv2(
    video: Path, debut: float, fin: float, sortie: Path
) -> dict:
    """Repli sans PyAV : OpenCV écrit un MP4 SANS piste audio."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Impossible d'ouvrir la vidéo {video.name}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_MSEC, debut * 1000)
        ecrivain = cv2.VideoWriter(
            str(sortie), cv2.VideoWriter_fourcc(*"mp4v"), fps, (largeur, hauteur)
        )
        try:
            while True:
                temps = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if temps > fin:
                    break
                ok, image = cap.read()
                if not ok:
                    break
                ecrivain.write(image)
        finally:
            ecrivain.release()
    finally:
        cap.release()
    return {"chemin": sortie, "debut": debut, "fin": fin, "audio": False, "repli": True}


def _image_cle_avant(video: Path, debut: float) -> float | None:
    """Timestamp de la dernière image clé (keyframe) antérieure à `debut`.

    Un MP4 ne peut pas commencer à décoder au milieu d'un groupe d'images : on
    démarre donc à l'image clé qui précède le moment demandé. Passe 1 sur le
    fichier (démuxage seul, sans décodage : très rapide).
    """
    import av

    derniere: float | None = None
    with av.open(str(video)) as entree:
        flux_video = entree.streams.video[0]
        for paquet in entree.demux([flux_video]):
            if paquet.dts is None:
                continue
            t = float((paquet.pts if paquet.pts is not None else paquet.dts) * paquet.time_base)
            if t > debut:
                break
            if paquet.is_keyframe:
                derniere = t
    return derniere


def extraire_extrait(
    timestamp: float,
    marge: float = 5.0,
    chemin_video: str | Path | None = None,
    destination: str | Path | None = None,
) -> dict:
    """Extrait [timestamp - marge, timestamp + marge] en MP4, piste audio comprise.

    Renvoie {chemin, debut, fin, duree, audio, repli}. En cas d'absence de PyAV,
    on bascule sur OpenCV (sans son) plutôt que d'échouer.

    IMPORTANT (limite assumée) : l'extrait démarre à l'IMAGE CLÉ précédant le
    début demandé. Sans réencodage, on ne peut pas couper au milieu d'un groupe
    d'images : sinon le début du clip serait gris/figé. Le champ `debut` renvoyé
    est donc le début RÉEL du fichier ; un MP4 aux images clés rares produit un
    extrait plus long que ±marge (mais toujours lisible et sans perte).
    """
    video = Path(chemin_video) if chemin_video else video_courante()
    if not video.exists():
        raise ValueError(f"Vidéo introuvable : {video}")
    debut_voulu = max(0.0, float(timestamp) - float(marge))
    fin_voulue = float(timestamp) + float(marge)
    sortie = Path(destination) if destination else (
        dossier_exports() / f"extrait_{mmss(timestamp).replace(':', 'm')}s_P{marge:.0f}s.mp4"
    )
    sortie.parent.mkdir(parents=True, exist_ok=True)

    try:
        import av  # PyAV : démuxage + réencapsulation (aucun réencodage)
    except ImportError:  # repli documenté : MP4 sans son
        return _extraire_repli_cv2(video, debut_voulu, fin_voulue, sortie)

    with av.open(str(video)) as entree:
        video_in = entree.streams.video[0]
        audio_in = entree.streams.audio[0] if entree.streams.audio else None
        flux = [video_in] + ([audio_in] if audio_in else [])
        # Départ = dernière image clé avant le début voulu.
        # On évite volontairement le seek de PyAV : sur ce type de fichier
        # (images clés rares, vérifié : 3 clés pour 29 s) il retombe sur la
        # dernière clé et l'extrait serait vide.
        t0 = _image_cle_avant(video, debut_voulu)
        if t0 is None:  # aucune clé avant le début : on part du début voulu
            t0 = debut_voulu

        with av.open(str(sortie), "w") as sortie_av:
            video_out = sortie_av.add_stream_from_template(video_in)
            audio_out = sortie_av.add_stream_from_template(audio_in) if audio_in else None
            correspondance = {video_in: video_out}
            if audio_in is not None:
                correspondance[audio_in] = audio_out

            dernier = 0.0
            for paquet in entree.demux(flux):
                if paquet.dts is None:  # paquets de fin de flux : inutiles ici
                    continue
                base = float(paquet.time_base)
                t = float((paquet.pts if paquet.pts is not None else paquet.dts) * base)
                if t < t0 - 1e-6:
                    continue
                if t > fin_voulue:
                    break
                paquet.stream = correspondance[paquet.stream]
                # Décalage vers 0 en CONSERVANT l'écart pts/dts (images B),
                # sinon le muxeur MP4 refuse (ordre des images cassé).
                delta = int(round(t0 / base))
                if paquet.pts is not None:
                    paquet.pts = max(0, paquet.pts - delta)
                paquet.dts = max(0, paquet.dts - delta)
                sortie_av.mux(paquet)
                dernier = t - t0

    return {
        "chemin": sortie,
        "debut": round(t0 or debut_voulu, 2),
        "fin": round(fin_voulue, 2),
        "duree": round(dernier, 2),
        "audio": audio_in is not None,
        "repli": False,
    }


def sonde(chemin: str | Path) -> dict:
    """Petit résumé technique d'un fichier vidéo (durée, pistes, taille)."""
    import av

    chemin = Path(chemin)
    with av.open(str(chemin)) as conteneur:
        return {
            "octets": chemin.stat().st_size,
            "duree": round(float(conteneur.duration / av.time_base), 2) if conteneur.duration else None,
            "video": len(conteneur.streams.video),
            "audio": len(conteneur.streams.audio),
        }


# --------------------------------------------------------------------------- #
# 3. Rapport Markdown (+ PDF facultatif)
# --------------------------------------------------------------------------- #
def vers_markdown(
    question: str, resultats: list[dict], video: str | Path | None = None, langue: str = "fr"
) -> str:
    """Rapport de recherche en Markdown, prêt à coller dans un compte-rendu."""
    video = Path(video) if video else video_courante()
    lignes = [
        f"# 🎬 {NOM} — rapport de recherche",
        "",
        f"**{SLOGAN}**",
        "",
        f"- **Date** : {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        f"- **Vidéo** : `{video.name}`",
        (
            f"- **Question** : « {question.strip() or '(non précisée)'} »"
            if langue == "fr"
            else f"- **Query** : \"{question.strip() or '(none)'}\""
        ),
        f"- **Nombre de résultats** : {len(resultats)}",
        "",
        "| Rang | Timecode | Similarité | Frame |",
        "|---:|:---:|---:|---|",
    ]
    for rang, r in enumerate(resultats, start=1):
        lignes.append(
            f"| {rang} | {mmss(float(r['timestamp']))} | {_sim(r):.3f} | "
            f"`{r.get('image', '')}` |"
        )
    lignes += [
        "",
        "> Recherche : SigLIP2 (ViT-B-16-SigLIP2) + Chroma (distance cosinus).",
        f"> Généré par {NOM} — atelier ESSAT Gabès.",
        "",
    ]
    return "\n".join(lignes)


def rapport_pdf(
    question: str,
    resultats: list[dict],
    video: str | Path | None = None,
    destination: str | Path | None = None,
) -> Path | None:
    """PDF facultatif (nécessite fpdf2). Renvoie None si fpdf2 est absent."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    pdf = FPDF(format="A4")
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"{NOM} - rapport de recherche", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 6, SLOGAN, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.ln(4)
    pdf.multi_cell(0, 6, f"Video : {Path(video or video_courante()).name}\n"
                         f"Question : {question or '(non precisee)'}\n"
                         f"Date : {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    pdf.ln(4)
    for rang, r in enumerate(resultats, start=1):
        pdf.multi_cell(
            0, 6,
            f"{rang}. {mmss(float(r['timestamp']))} - similarite {_sim(r):.3f} - {r.get('image', '')}",
        )
    sortie = Path(destination) if destination else _nom_fichier("rapport", "pdf")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(sortie))
    return sortie


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question = sys.argv[1] if len(sys.argv) > 1 else "a technician inspecting a machine"
    from video_retriever import search_images

    resultats = search_images(question, 3)
    if not resultats:
        raise SystemExit("Aucun résultat : indexer la vidéo d'abord (video_indexer.py)")
    print(f'Question : "{question}" -> {len(resultats)} résultats')

    # 1. CSV / JSON / Markdown
    for format_, chemin in exporter(resultats, question).items():
        print(f"  {format_:>4} : {chemin.relative_to(ROOT)} ({chemin.stat().st_size} octets)")

    # 2. Extrait vidéo autour du meilleur moment
    meilleur = float(resultats[0]["timestamp"])
    extrait = extraire_extrait(meilleur, marge=3.0)
    infos = sonde(extrait["chemin"])
    print(
        f"  clip : {extrait['chemin'].name} — {infos['duree']} s, "
        f"vidéo={infos['video']}, audio={infos['audio']} ({infos['octets']} octets)"
    )
    assert infos["video"] == 1, "l'extrait doit contenir une piste vidéo"
    print(f"  piste audio conservée : {bool(infos['audio'])}")

    # 3. PDF facultatif
    pdf = rapport_pdf(question, resultats)
    print("  pdf :", pdf.relative_to(ROOT) if pdf else "fpdf2 absent -> Markdown seulement (normal)")
