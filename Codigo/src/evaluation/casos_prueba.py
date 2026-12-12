"""Casos de prueba del comportamiento inteligente del modelo."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CASE_LABELS = {
    1: "Alta diversificación económica",
    2: "Alta concentración comercial",
    3: "Predominio manufacturero",
    4: "Baja cantidad de unidades económicas",
    5: "Estructura similar a otro con mejores indicadores",
}


def _row_info(row, y_pred) -> dict:
    return {
        "cvegeo": row["cvegeo"],
        "municipio": f'{row.get("NOM_MUN", "")}, {row.get("nom_ent", row.get("entidad", ""))}',
        "observado": round(float(row["EstisiOCU"]), 4),
        "estimado": round(float(y_pred), 4),
        "error_abs": round(abs(float(row["EstisiOCU"]) - float(y_pred)), 4),
    }


def run_casos_prueba(df: pd.DataFrame, features: list[str], model) -> pd.DataFrame:
    """Evalúa los 5 casos de prueba con el modelo entrenado."""
    X = df[features]
    preds = model.predict(X)
    df = df.assign(_pred=preds)

    results = []

    min_est = df["n_establecimientos"].quantile(0.25)

    # Caso 1: mayor diversificación
    c1 = df[df["n_establecimientos"] >= min_est].nlargest(1, "diversificacion").iloc[0]
    r = _row_info(c1, c1["_pred"])
    r.update(caso=1, descripcion=CASE_LABELS[1],
             detalle=f'diversificación={c1["diversificacion"]:.3f}, {int(c1["n_establecimientos"]):,} establecimientos')
    results.append(r)

    # Caso 2: mayor concentración comercial
    c2 = df[df["n_establecimientos"] >= min_est].nlargest(1, "grp_comercio").iloc[0]
    r = _row_info(c2, c2["_pred"])
    r.update(caso=2, descripcion=CASE_LABELS[2],
             detalle=f'comercio={c2["grp_comercio"]:.1%} de los establecimientos')
    results.append(r)

    # Caso 3: predominio manufacturero
    c3 = df[df["n_establecimientos"] >= min_est].nlargest(1, "grp_manufactura").iloc[0]
    r = _row_info(c3, c3["_pred"])
    r.update(caso=3, descripcion=CASE_LABELS[3],
             detalle=f'manufactura={c3["grp_manufactura"]:.1%} de los establecimientos')
    results.append(r)

    # Caso 4: baja cantidad de unidades económicas
    c4 = df.nsmallest(1, "n_establecimientos").iloc[0]
    r = _row_info(c4, c4["_pred"])
    r.update(caso=4, descripcion=CASE_LABELS[4],
             detalle=f'solo {int(c4["n_establecimientos"]):,} establecimientos registrados')
    results.append(r)

    # Caso 5: vecino con estructura similar pero mejores indicadores
    scaler = StandardScaler()
    Z = scaler.fit_transform(df[features].fillna(0))
    focal_idx = df["diversificacion"].median()
    focal = df.index[df["n_establecimientos"] >= min_est][
        (df.loc[df["n_establecimientos"] >= min_est, "diversificacion"] - focal_idx).abs().argmin()
    ]
    i = df.index.get_loc(focal)
    dists = np.linalg.norm(Z - Z[i], axis=1)
    dists[i] = np.inf
    better = df[(df["EstisiOCU"] > df.loc[focal, "EstisiOCU"]) & (df["n_establecimientos"] >= min_est)]
    cand = better.loc[better.index.intersection(df.index)]
    if len(cand):
        j_pos = np.argmin([dists[df.index.get_loc(j)] for j in cand.index])
        j = cand.index[j_pos]
        rf = df.loc[focal]
        rj = df.loc[j]
        results.append({
            "cvegeo": rf["cvegeo"],
            "municipio": f'{rf["NOM_MUN"]}, {rf.get("nom_ent", "")} (focal)',
            "observado": round(float(rf["EstisiOCU"]), 4),
            "estimado": round(float(rf["_pred"]), 4),
            "error_abs": round(abs(float(rf["EstisiOCU"]) - rf["_pred"]), 4),
            "caso": 5, "descripcion": CASE_LABELS[5],
            "detalle": (
                f'similar a {rj["NOM_MUN"]} ({rj.get("nom_ent", "")}): '
                f'observado focal={rf["EstisiOCU"]:.3f} vs vecino={rj["EstisiOCU"]:.3f}; '
                f'estimación focal={rf["_pred"]:.3f}'
            ),
        })

    out = pd.DataFrame(results)
    return out
