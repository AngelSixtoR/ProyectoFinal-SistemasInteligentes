"""Pipeline principal: datos → variables → modelos → evaluación → análisis."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis.interpretacion_resultados import (  # noqa: E402
    importance_plot, pred_vs_obs_plot, residuals_plot,
)
from src.data.carga_y_limpieza import PROCESSED, build_dataset  # noqa: E402
from src.evaluation.casos_prueba import run_casos_prueba  # noqa: E402
from src.evaluation.metricas import compute_metrics, format_metrics  # noqa: E402
from src.features.construccion_variables import (  # noqa: E402
    build_features, get_feature_columns,
)
from src.models.decision_tree import build_model as build_dt  # noqa: E402
from src.models.random_forest import build_model as build_rf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS_DIR = ROOT / "modelos" / "modelos_entrenados"
TARGET = "EstisiOCU"


def main() -> None:
    print("=" * 60)
    print("Proyecto SI — Estructura económica y dinamismo laboral")
    print("=" * 60)

    # 1. Datos
    print("\n[1/5] Cargando e integrando datos...")
    if PROCESSED.exists():
        raw = pd.read_csv(PROCESSED, dtype={"CVEGEO": str, "cvegeo": str})
        print(f"  Dataset previo: {raw.shape[0]} municipios")
    else:
        raw = build_dataset()
        print(f"  Dataset construido: {raw.shape[0]} municipios")

    # 2. Variables
    print("[2/5] Construyendo variables...")
    df = build_features(raw)
    features = get_feature_columns(df)
    print(f"  {len(features)} predictoras: {', '.join(features[:6])} ...")

    X = df[features].fillna(0.0)
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42
    )
    print(f"  Train={len(X_train)}  Test={len(X_test)}")

    # 3. Modelos
    print("[3/5] Entrenando modelos...")
    results = {}
    fitted = {}
    for name, builder in [("decision_tree", build_dt), ("random_forest", build_rf)]:
        model = builder()
        model.fit(X_train, y_train)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        pred_test = model.predict(X_test)
        m = compute_metrics(y_test, pred_test)
        m["cv_r2_mean"] = float(cv.mean())
        m["cv_r2_std"] = float(cv.std())
        results[name] = m
        fitted[name] = model
        print(f"  {name:14s} {format_metrics(m)}  (CV R²={cv.mean():.3f}±{cv.std():.3f})")

    best_name = max(results, key=lambda k: results[k]["R2"])
    best = fitted[best_name]
    print(f"  Mejor modelo: {best_name}")

    # Baseline: predecir siempre la media del conjunto de entrenamiento
    baseline = compute_metrics(y_test, np.full(len(y_test), y_train.mean()))
    baseline["pred"] = float(y_train.mean())
    results["baseline"] = baseline
    print(f"  {'baseline':14s} {format_metrics(baseline)}  (pred={y_train.mean():.4f})")

    # 4. Evaluación
    print("[4/5] Evaluación y casos de prueba...")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics").mkdir(exist_ok=True)
    (RESULTS / "predictions").mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS / "metrics" / "metricas.json", "w", encoding="utf-8") as f:
        json.dump({"target": TARGET, "best": best_name, "models": results}, f, indent=2)

    y_pred_best = best.predict(X_test)
    pd.DataFrame({
        "cvegeo": df.loc[idx_test, "cvegeo"].values,
        "municipio": df.loc[idx_test, "NOM_MUN"].values,
        "observado": y_test.values,
        "estimado": y_pred_best,
    }).to_csv(RESULTS / "predictions" / "predicciones_prueba.csv", index=False, encoding="utf-8")

    # Brecha municipal: observado - estimado (modelo ganador) sobre los 266 municipios
    pred_all = best.predict(X)
    brecha = pd.DataFrame({
        "cvegeo": df["cvegeo"].values,
        "municipio": df["NOM_MUN"].values,
        "entidad": df.get("nom_ent", pd.Series("", index=df.index)).values,
        "split": np.where(df.index.isin(idx_test), "prueba", "entrenamiento"),
        "observado": y.values,
        "estimado": pred_all,
    })
    brecha["brecha"] = brecha["observado"] - brecha["estimado"]
    brecha = brecha.sort_values("brecha", ascending=False).reset_index(drop=True)
    brecha.to_csv(RESULTS / "predictions" / "brecha_municipios.csv", index=False,
                  encoding="utf-8")
    print(f"  Brechas: {len(brecha)} municipios, "
          f"máx={brecha['brecha'].max():+.4f}, mín={brecha['brecha'].min():+.4f}")

    casos = run_casos_prueba(df, features, best)
    casos.to_csv(RESULTS / "predictions" / "casos_prueba.csv", index=False, encoding="utf-8")
    print("\n  Casos de prueba:")
    for _, r in casos.iterrows():
        print(f"   [{int(r['caso'])}] {r['municipio']}: obs={r['observado']:.3f} "
              f"est={r['estimado']:.3f} err={r['error_abs']:.3f} — {r['detalle'][:70]}")

    # 5. Análisis
    print("\n[5/5] Figuras e interpretación...")
    imp = importance_plot(best, features, RESULTS / "figures" / "importancia_variables.png")
    pred_vs_obs_plot(y_test, y_pred_best, RESULTS / "figures" / "pred_vs_observado.png")
    residuals_plot(y_test, y_pred_best, RESULTS / "figures" / "residuos.png")
    imp.to_csv(RESULTS / "metrics" / "importancia_variables.csv", encoding="utf-8")

    joblib.dump(best, MODELS_DIR / f"{best_name}.joblib")
    joblib.dump(fitted["decision_tree"], MODELS_DIR / "decision_tree.joblib")
    joblib.dump(fitted["random_forest"], MODELS_DIR / "random_forest.joblib")

    print("\n" + "=" * 60)
    print(f"RESULTADO FINAL ({best_name}): {format_metrics(results[best_name])}")
    print(f"Figuras:    {RESULTS / 'figures'}")
    print(f"Métricas:   {RESULTS / 'metrics' / 'metricas.json'}")
    print(f"Modelos:    {MODELS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
