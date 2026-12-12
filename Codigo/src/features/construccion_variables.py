"""Construcción de variables predictoras a partir de DENUE agregado."""
import numpy as np
import pandas as pd

SCIAN_GROUPS = {
    "agro": ["11", "12", "13"],
    "mineria": ["21"],
    "energia": ["22"],
    "construccion": ["23"],
    "manufactura": ["31", "32", "33"],
    "comercio_may": ["43"],
    "comercio_min": ["46"],
    "transporte": ["48", "49"],
    "informacion": ["51"],
    "financiero": ["52"],
    "inmobiliario": ["53"],
    "profesionales": ["54"],
    "corporativo": ["55"],
    "serv_admin": ["56"],
    "educativo": ["61"],
    "salud": ["62"],
    "esparcimiento": ["71"],
    "hospedaje": ["72"],
    "otros_serv": ["81"],
    "gobierno": ["93"],
}

SIZE_MICRO = ["po_0 a 5 personas", "po_0a5"]
FEATURE_EXCLUDE = {
    "cvegeo", "CVEGEO", "CVE_ENT", "CVE_MUN", "NOM_MUN", "T15ymas",
    "EstisiPEA", "EstisiOCU", "EstisiINF", "PEA", "OCUPADOS",
    "entidad", "municipio_denue", "nom_ent",
}


def _div_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("div_")]


def _po_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("po_")]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deriva indicadores de estructura económica municipal."""
    out = df.copy()
    div_cols = _div_cols(out)
    po_cols = _po_cols(out)

    out["log_establecimientos"] = np.log1p(out["n_establecimientos"])

    total = out["n_establecimientos"].replace(0, np.nan)

    for c in div_cols:
        out[f"share_{c[4:]}"] = out[c] / total

    shares = out[[f"share_{c[4:]}" for c in div_cols]].fillna(0.0)
    p = shares.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(np.where(p > 0, p, 1.0)), 0.0)
    entropy = -(p * logp).sum(axis=1)
    k = (p > 0).sum(axis=1)
    out["diversificacion"] = np.where(k > 1, entropy / np.log(k), 0.0)
    out["concentracion_hhi"] = (p**2).sum(axis=1)

    for name, divs in SCIAN_GROUPS.items():
        cols = [f"div_{d}" for d in divs if f"div_{d}" in out.columns]
        out[f"grp_{name}"] = out[cols].sum(axis=1) / total if cols else 0.0
    out["grp_comercio"] = out.get("grp_comercio_may", 0) + out.get("grp_comercio_min", 0)
    out["grp_servicios"] = (
        out.get("grp_informacion", 0) + out.get("grp_financiero", 0)
        + out.get("grp_inmobiliario", 0) + out.get("grp_profesionales", 0)
        + out.get("grp_corporativo", 0) + out.get("grp_serv_admin", 0)
        + out.get("grp_educativo", 0) + out.get("grp_salud", 0)
        + out.get("grp_esparcimiento", 0) + out.get("grp_hospedaje", 0)
        + out.get("grp_otros_serv", 0)
    )

    size_map = {c: c for c in po_cols}
    micro = next((c for c in po_cols if "0 a 5" in c or "0a5" in c), None)
    large = next((c for c in po_cols if "101" in c or "251" in c), None)
    out["share_micro"] = out[micro] / total if micro else 0.0
    out["share_grande"] = out[large] / total if large else 0.0
    if large:
        out["share_mediano"] = 1.0 - out["share_micro"] - out["share_grande"]
    del size_map

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Predictoras: tamaño, composición sectorial, diversificación y tamaño empresarial."""
    prefs = ("grp_",)
    exact = (
        "n_establecimientos", "log_establecimientos",
        "share_micro", "share_mediano", "share_grande",
        "diversificacion", "concentracion_hhi",
    )
    feats = [c for c in df.columns if c in exact or c.startswith(prefs)]
    return feats
