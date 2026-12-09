"""Interface ClipRAG : thème, marque, composants et onglets.

Ce dossier regroupe tout ce qui est « présentation », pour que app.py reste un
simple point d'entrée : thème (couleurs, CSS), branding (logo, slogan),
composants (cartes, badges, frise), onglets, barre latérale et traductions.
"""

import importlib.util


def module_disponible(nom: str) -> bool:
    """Le module existe-t-il dans le projet ? (testé sans l'importer)"""
    return importlib.util.find_spec(nom) is not None
