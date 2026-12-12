"""Carga y limpieza de DENUE e ILMM; integración por municipio."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DENUE_RAW = ROOT / "Datos abiertos" / "raw" / "DENUE"
ILMM_XLSX = (
    ROOT
    / "Datos abiertos"
    / "ILMM"
    / "ilmm_2025_bd_xlsx"
    / "base_datos"
    / "EAP_ESTIMACIONES_PEA_OCU_INF_2025_T1.xlsx"
)
PROCESSED = ROOT / "Datos abiertos" / "processed" / "datos_limpios_integrados.csv"

DENUE_COLS = ["cve_ent", "cve_mun", "entidad", "municipio", "codigo_act", "per_ocu"]

ENTITY_NAMES = {
    "01": "Aguascalientes", "02": "Baja California", "03": "Baja California Sur",
    "04": "Campeche", "05": "Coahuila de Zaragoza", "06": "Colima", "07": "Chiapas",
    "08": "Chihuahua", "09": "Ciudad de México", "10": "Durango", "11": "Guanajuato",
    "12": "Guerrero", "13": "Hidalgo", "14": "Jalisco", "15": "México",
    "16": "Michoacán de Ocampo", "17": "Morelos", "18": "Nayarit", "19": "Nuevo León",
    "20": "Oaxaca", "21": "Puebla", "22": "Querétaro", "23": "Quintana Roo",
    "24": "San Luis Potosí", "25": "Sinaloa", "26": "Sonora", "27": "Tabasco",
    "28": "Tamaulipas", "29": "Tlaxcala", "30": "Veracruz de Ignacio de la Llave",
    "31": "Yucatán", "32": "Zacatecas",
}


def load_denue() -> pd.DataFrame:
    """Lee todos los CSV del DENUE en raw/ y normaliza columnas."""
    files = sorted(DENUE_RAW.rglob("denue_inegi_*.csv"))
    if not files:
        raise FileNotFoundError(f"No se encontraron CSV de DENUE en {DENUE_RAW}")
    parts = []
    for f in files:
        df = pd.read_csv(
            f,
            usecols=lambda c: c.lower() in DENUE_COLS,
            dtype="str",
            encoding="latin-1",
            low_memory=False,
        )
        df.columns = [c.lower() for c in df.columns]
        parts.append(df)
    denue = pd.concat(parts, ignore_index=True)
    denue["cvegeo"] = denue["cve_ent"] + denue["cve_mun"]
    denue["codigo_act"] = denue["codigo_act"].str.strip().str[:6]
    denue = denue[denue["codigo_act"].str.fullmatch(r"\d{6}", na=False)]
    return denue


def load_ilmm() -> pd.DataFrame:
    """Lee las estimaciones municipales del ILMM 2025 T1."""
    ilmm = pd.read_excel(ILMM_XLSX, dtype={"CVEGEO": str, "CVE_ENT": str, "CVE_MUN": str})
    ilmm["CVEGEO"] = ilmm["CVEGEO"].str.zfill(5)
    return ilmm


def aggregate_denue(denue: pd.DataFrame) -> pd.DataFrame:
    """Agrega establecimientos por municipio: totales, por división SCIAN y tamaño."""
    denue = denue.copy()
    denue["division"] = denue["codigo_act"].str[:2]

    totales = (
        denue.groupby("cvegeo")
        .agg(
            n_establecimientos=("id" if "id" in denue.columns else "codigo_act", "size"),
            entidad=("entidad", "first"),
            municipio_denue=("municipio", "first"),
        )
        .reset_index()
    )

    div = (
        denue.groupby(["cvegeo", "division"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("div_")
        .reset_index()
    )

    tam = (
        denue.groupby(["cvegeo", "per_ocu"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("po_")
        .reset_index()
    )

    base = totales.merge(div, on="cvegeo", how="left").merge(tam, on="cvegeo", how="left")
    return base.fillna(0)


def build_dataset() -> pd.DataFrame:
    """Integra DENUE agregado con indicadores ILMM; guarda processed/."""
    denue = load_denue()
    base = aggregate_denue(denue)
    ilmm = load_ilmm()

    ilmm_cols = [
        "CVEGEO", "CVE_ENT", "CVE_MUN", "NOM_MUN", "T15ymas",
        "EstisiPEA", "EstisiOCU", "EstisiINF", "PEA", "OCUPADOS",
    ]
    df = base.merge(ilmm[ilmm_cols], left_on="cvegeo", right_on="CVEGEO", how="inner")

    df["entidad"] = df["entidad"].fillna(df["CVE_ENT"].map(ENTITY_NAMES))
    df["nom_ent"] = df["CVE_ENT"].map(ENTITY_NAMES)

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    data = build_dataset()
    print(f"Dataset integrado: {data.shape[0]} municipios, {data.shape[1]} columnas")
    print(f"Guardado en: {PROCESSED}")
