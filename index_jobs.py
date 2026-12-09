"""INDEXATION EN ARRIÈRE-PLAN ClipRAG — thread, annulation, temps restant.

Pourquoi un thread ? Indexer une vidéo prend du temps (extraction + SigLIP2).
Dans Streamlit, un appel bloquant gèle TOUTE l'interface ; ici l'indexation
tourne dans un thread et l'interface se contente de lire son état.

Points clés :
- l'état vit dans un dictionnaire **au niveau du module** (donc du serveur), pas
  dans `st.session_state` : le thread et l'interface ne partagent pas la session ;
- **annulation coopérative** : le thread vérifie un `threading.Event` à chaque
  progression et lève `AnnulationDemandee` ; `index_video` libère alors la vidéo
  (try/finally) et les frames déjà écrites restent en base — la reprise
  fonctionne, c'est voulu ;
- **temps restant** estimé par règle de trois sur la progression : reste ≈
  écoulé × (1 − f) / f.

Lancement : uv run python index_jobs.py --demo
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


class AnnulationDemandee(Exception):
    """Levée dans le thread d'indexation pour interrompre proprement."""


ETATS = ("attente", "en_cours", "termine", "annule", "erreur")


@dataclass
class EtatJob:
    """État observable d'une indexation (lu par l'interface, jamais modifié par elle)."""

    identifiant: str
    etat: str = "attente"
    fraction: float = 0.0
    message: str = ""
    frames: int = 0
    erreur: str | None = None
    demarre: float = field(default_factory=time.time)
    fini: float | None = None
    annulation: threading.Event = field(default_factory=threading.Event, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)

    # --- Calculs dérivés ------------------------------------------------ #
    def ecoule(self) -> float:
        return (self.fini or time.time()) - self.demarre

    def reste(self) -> float | None:
        """Secondes restantes estimées (None tant qu'on n'a pas de progression)."""
        if self.etat not in ("en_cours", "attente"):
            return 0.0
        if self.fraction <= 0.01:
            return None
        return max(0.0, self.ecoule() * (1.0 - self.fraction) / self.fraction)

    def instantane(self) -> dict:
        """Copie simple à afficher (sans Event ni Thread, non sérialisables)."""
        reste = self.reste()
        return {
            "identifiant": self.identifiant,
            "etat": self.etat,
            "fraction": round(self.fraction, 4),
            "message": self.message,
            "frames": self.frames,
            "erreur": self.erreur,
            "ecoule": round(self.ecoule(), 1),
            "reste": None if reste is None else round(reste, 1),
        }


# Registre partagé par le serveur (survit aux reruns de Streamlit)
_JOBS: dict[str, EtatJob] = {}
_VERROU = threading.Lock()
_COMPTEUR = [0]


def _nouvel_identifiant() -> str:
    with _VERROU:
        _COMPTEUR[0] += 1
        return f"job{_COMPTEUR[0]:03d}"


def _maj(job: EtatJob, **champs) -> None:
    """Met à jour l'état sous verrou (plusieurs lecteurs possibles)."""
    with _VERROU:
        for cle, valeur in champs.items():
            setattr(job, cle, valeur)


def _executer(job: EtatJob, chemin: Path | None, plan, bibliotheque: bool) -> None:
    """Corps du thread : indexe, met l'état à jour, gère l'annulation."""
    import video_indexer

    _maj(job, etat="en_cours", message="Ouverture de la vidéo...")

    def progression(fraction: float, message: str) -> None:
        if job.annulation.is_set():
            raise AnnulationDemandee()
        _maj(job, fraction=float(fraction), message=message)

    try:
        if bibliotheque:
            import library

            ajoutees = library.indexer_dans_collection(chemin, progression=progression, plan=plan)
        else:
            # Mode une vidéo : on indexe la vidéo COURANTE, sans jamais changer
            # de vidéo en arrière-plan (ce serait une opération destructrice
            # invisible). Le changement passe par charger_video/changer_video.
            ajoutees = video_indexer.index_video(progression=progression, plan=plan)
        _maj(
            job,
            etat="termine",
            fraction=1.0,
            frames=int(ajoutees),
            message=f"{ajoutees} frame(s) indexée(s)",
            fini=time.time(),
        )
    except AnnulationDemandee:
        _maj(
            job,
            etat="annule",
            message="Indexation annulée (les frames déjà écrites sont conservées)",
            fini=time.time(),
        )
    except Exception as e:  # vidéo illisible, disque plein…
        _maj(job, etat="erreur", erreur=str(e), message=f"Échec : {e}", fini=time.time())


def demarrer(
    chemin: str | Path | None = None, plan: list[float] | None = None, bibliotheque: bool = False
) -> str:
    """Démarre une indexation en tâche de fond et renvoie l'identifiant du job.

    En mode une vidéo (`bibliotheque=False`), `chemin` n'est accepté que s'il
    désigne la vidéo courante : changer de vidéo vide l'index, ce qui ne doit
    jamais arriver dans un thread (l'utilisateur ne le verrait pas).
    """
    import video_indexer

    if not bibliotheque and chemin is not None:
        courante = video_indexer.video_courante()
        if Path(chemin).resolve() != courante.resolve():
            raise ValueError(
                f"Le mode une vidéo indexe « {courante.name} ». Pour une autre vidéo, "
                "appelle changer_video() d'abord, ou utilise bibliotheque=True."
            )
    job = EtatJob(identifiant=_nouvel_identifiant(), message="En attente...")
    with _VERROU:
        _JOBS[job.identifiant] = job
    job.thread = threading.Thread(
        target=_executer,
        args=(job, Path(chemin) if chemin else None, plan, bibliotheque),
        name=f"cliprag-{job.identifiant}",
        daemon=True,  # ne bloque pas la fermeture du serveur
    )
    job.thread.start()
    return job.identifiant


def etat(identifiant: str) -> dict:
    """Instantané d'un job (dict simple)."""
    job = _JOBS.get(identifiant)
    if job is None:
        raise KeyError(f"Job inconnu : {identifiant}")
    return job.instantane()


def jobs() -> list[str]:
    """Identifiants de tous les jobs connus (du plus ancien au plus récent)."""
    return list(_JOBS)


def jobs_actifs() -> list[str]:
    """Identifiants des jobs encore en cours."""
    return [i for i, j in _JOBS.items() if j.etat in ("attente", "en_cours")]


def annuler(identifiant: str) -> bool:
    """Demande l'annulation (effective à la prochaine progression)."""
    job = _JOBS.get(identifiant)
    if job is None or job.etat not in ("attente", "en_cours"):
        return False
    job.annulation.set()
    _maj(job, message="Annulation demandée...")
    return True


def attendre(identifiant: str, timeout: float | None = None) -> dict:
    """Attend la fin du job (utile en CLI et dans les tests)."""
    job = _JOBS.get(identifiant)
    if job is None:
        raise KeyError(f"Job inconnu : {identifiant}")
    if job.thread is not None:
        job.thread.join(timeout)
    return job.instantane()


def oublier(identifiant: str) -> None:
    """Retire un job terminé du registre (ménage mémoire)."""
    job = _JOBS.get(identifiant)
    if job is not None and job.etat not in ("attente", "en_cours"):
        with _VERROU:
            _JOBS.pop(identifiant, None)


def _cli() -> int:
    analyseur = argparse.ArgumentParser(description="Indexation ClipRAG en arrière-plan")
    analyseur.add_argument("--video", help="vidéo à indexer (défaut : vidéo courante)")
    analyseur.add_argument("--demo", action="store_true", help="démo : démarre puis annule")
    analyseur.add_argument("--annuler-apres", type=float, default=1.5)
    analyseur.add_argument(
        "--bibliotheque", action="store_true", help="indexe dans la collection dédiée de la vidéo"
    )
    arguments = analyseur.parse_args()

    identifiant = demarrer(arguments.video, bibliotheque=arguments.bibliotheque)
    print(f"Job {identifiant} démarré (thread). Suivi :")
    while True:
        instantane = etat(identifiant)
        reste = instantane["reste"]
        print(
            f"\r  {instantane['etat']:<9} {instantane['fraction']:>5.1%}  "
            f"reste {reste if reste is not None else '—'}s  {instantane['message'][:40]}",
            end="",
        )
        if arguments.demo and instantane["fraction"] >= 0.2 and instantane["etat"] == "en_cours":
            print("\n  -> annulation demandée")
            annuler(identifiant)
        if instantane["etat"] not in ("attente", "en_cours"):
            break
        time.sleep(0.2)
    final = etat(identifiant)
    print(f"\nÉtat final : {final['etat']} | frames : {final['frames']} | écoulé {final['ecoule']} s")
    if final["erreur"]:
        print(f"Erreur : {final['erreur']}")
    return 0 if final["etat"] in ("termine", "annule") else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(_cli())
