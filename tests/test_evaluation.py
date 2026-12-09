"""TESTS DE L'ÉVALUATION (étape 10) — métriques vérifiées à la main.

Lancement : uv run python tests/test_evaluation.py

Aucun modèle n'est chargé : la fonction de recherche est remplacée par une
liste fixe, ce qui rend les attendus calculables à la main.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluation

JEU = [
    {"question": "q1", "attendu": [10.0]},
    {"question": "q2", "attendu": [20.0]},
    {"question": "q3", "attendu": [30.0, 31.0]},
]


def moteur_parfait(question, k):
    """Trouve toujours le bon moment en premier."""
    return {
        "q1": [{"timestamp": 10.0, "distance": 0.1}],
        "q2": [{"timestamp": 20.0, "distance": 0.1}],
        "q3": [{"timestamp": 31.0, "distance": 0.1}],
    }[question][:k]


def moteur_mitige(question, k):
    """q1 : juste ; q2 : raté ; q3 : juste mais en 2e position et décalé de 1 s."""
    resultats = {
        "q1": [{"timestamp": 10.0, "distance": 0.1}, {"timestamp": 99.0, "distance": 0.2}],
        "q2": [{"timestamp": 5.0, "distance": 0.1}, {"timestamp": 6.0, "distance": 0.2}],
        "q3": [{"timestamp": 2.0, "distance": 0.1}, {"timestamp": 30.0, "distance": 0.2}],
    }[question]
    return resultats[:k]


def test_evaluer_question():
    detail = evaluation.evaluer_question([{"timestamp": 10.0}, {"timestamp": 40.0}], [10.0], tolerance=3.0)
    assert detail["rang"] == 1 and detail["hit"] and detail["ecart"] == 0.0
    assert detail["precision"] == 1.0
    # écart de 1,5 s avec une tolérance de 3 s -> précision 0,5
    detail = evaluation.evaluer_question([{"timestamp": 11.5}], [10.0], tolerance=3.0)
    assert detail["hit"] and detail["precision"] == 0.5, detail
    # au-delà de la tolérance : pas de hit, précision 0
    detail = evaluation.evaluer_question([{"timestamp": 50.0}], [10.0], tolerance=3.0)
    assert not detail["hit"] and detail["precision"] == 0.0 and detail["rang"] is None
    # aucun résultat
    assert evaluation.evaluer_question([], [10.0])["precision"] == 0.0
    print("1. évaluer_question : rang, écart, précision ........ OK")


def test_metriques_globales():
    parfait = evaluation.evaluer(moteur_parfait, JEU, k=1, tolerance=3.0, mesurer_temps=False)
    assert parfait["recall_at_k"] == 1.0 and parfait["mrr"] == 1.0
    assert parfait["precision_temporelle"] == 1.0

    mitige = evaluation.evaluer(moteur_mitige, JEU, k=2, tolerance=3.0, mesurer_temps=False)
    # q1 OK (rang 1), q2 raté, q3 OK (rang 2, écart 0) -> recall 2/3, MRR (1 + 0 + 1/2)/3
    assert abs(mitige["recall_at_k"] - 2 / 3) < 1e-3, mitige["recall_at_k"]  # métrique arrondie à 4 décimales
    assert abs(mitige["mrr"] - (1 + 0 + 0.5) / 3) < 1e-3, mitige["mrr"]
    assert mitige["nb_questions"] == 3
    print(f"2. global : Recall {mitige['recall_at_k']:.3f} MRR {mitige['mrr']:.3f} ....... OK")


def test_k_limite():
    """Avec k=1, le 2e résultat ne compte pas : le recall doit chuter."""
    k1 = evaluation.evaluer(moteur_mitige, JEU, k=1, tolerance=3.0, mesurer_temps=False)
    k2 = evaluation.evaluer(moteur_mitige, JEU, k=2, tolerance=3.0, mesurer_temps=False)
    assert k1["recall_at_k"] < k2["recall_at_k"], (k1["recall_at_k"], k2["recall_at_k"])
    print(f"3. k limite bien le top : {k1['recall_at_k']:.2f} (k=1) < {k2['recall_at_k']:.2f} (k=2) OK")


def test_comparer():
    bilan = evaluation.comparer(
        {"parfait": moteur_parfait, "mitige": moteur_mitige}, JEU, k=2, tolerance=3.0
    )
    assert bilan["meilleure"] == "parfait", bilan
    assert [r["nom"] for r in bilan["resultats"]] == ["parfait", "mitige"]
    print("4. comparaison : classe par Recall puis MRR .......... OK")


def test_charger_jeu():
    with tempfile.TemporaryDirectory() as d:
        bon = Path(d) / "bon.json"
        bon.write_text('[{"question": "q", "attendu": [1, 2.5]}]', encoding="utf-8")
        jeu = evaluation.charger_jeu(bon)
        assert jeu == [{"question": "q", "attendu": [1.0, 2.5]}], jeu

        mauvais = Path(d) / "mauvais.json"
        mauvais.write_text('[{"question": "q"}]', encoding="utf-8")
        try:
            evaluation.charger_jeu(mauvais)
        except ValueError as e:
            assert "attendu" in str(e)
        else:
            raise AssertionError("un jeu sans « attendu » doit être refusé")

        casse = Path(d) / "casse.json"
        casse.write_text("{ pas du json", encoding="utf-8")
        try:
            evaluation.charger_jeu(casse)
        except ValueError as e:
            assert "JSON invalide" in str(e)
        else:
            raise AssertionError("un JSON invalide doit être refusé")
    print("5. chargement + validation du jeu ................... OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_evaluer_question()
    test_metriques_globales()
    test_k_limite()
    test_comparer()
    test_charger_jeu()
    print('{"etape": 10, "statut": "OK"}')
