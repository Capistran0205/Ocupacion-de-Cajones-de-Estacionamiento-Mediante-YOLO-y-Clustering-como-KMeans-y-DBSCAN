"""Fase 2: índice, deduplicación, asignación de cámara y muestra.

Uso (desde cualquier carpeta; las rutas se resuelven desde la raíz del proyecto):
    uv run python -m ocupacion_estacionamientos.ocupacion.data [configs/default.yaml]
"""
import sys
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from ocupacion_estacionamientos.config import carpeta_fase, cargar_config, ruta
from ocupacion_estacionamientos.estacionamiento.evaluacion import leer_coco, resumir_gt


def cargar_indice(ruta="data/interim/indice.parquet") -> pd.DataFrame:
    df = pd.read_parquet(ruta)
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def deduplicar(df: pd.DataFrame) -> pd.DataFrame:
    """Una sola imagen por instante, de forma determinista.
    El dataset no tiene augmentations, así que normalmente no habrá repetidos; se deja
    como salvaguarda y se prefiere la copia de test/valid."""
    prioridad = {"test": 0, "valid": 1, "train": 2}
    df = df.assign(_p=df["split"].map(prioridad).fillna(3))
    return (
        df.sort_values(["ts", "_p", "hash"])
        .drop_duplicates("ts", keep="first")
        .drop(columns="_p")
        .reset_index(drop=True)
    )


CAPACIDAD_A_CAMARA = {28: "cam_28", 40: "cam_40"}


def asignar_camara_gt(df: pd.DataFrame, gt: pd.DataFrame,
                      capacidades: dict = CAPACIDAD_A_CAMARA) -> pd.DataFrame:
    """Cámara según el número de espacios anotados por imagen (28 o 40).
    Las imágenes sin anotaciones heredan la cámara cuyo rango de fechas las contiene."""
    df = df.copy()
    if "archivo" not in df.columns:
        df["archivo"] = df["ruta"].map(lambda r: Path(r).name)
    df = df.merge(gt[["archivo", "n_total_gt"]], on="archivo", how="left")
    df["camara"] = df["n_total_gt"].map(capacidades)
    rangos = df.dropna(subset=["camara"]).groupby("camara")["ts"].agg(["min", "max"])
    for cam, r in rangos.iterrows():
        m = df["camara"].isna() & df["ts"].between(r["min"], r["max"])
        df.loc[m, "camara"] = cam
    df["camara"] = df["camara"].fillna("?")
    return df


def muestrear(df: pd.DataFrame, n: int, por: str = "camara", semilla: int = 42) -> pd.DataFrame:
    """Muestra proporcional por estrato, con semilla fija."""
    frac = min(1.0, n / len(df))
    return df.groupby(por).sample(frac=frac, random_state=semilla).reset_index(drop=True)


def figura_camaras(df: pd.DataFrame, salida, n: int = 3, semilla: int = 42) -> None:
    """Rejilla con `n` imágenes por cámara para la comprobación visual."""
    camaras = sorted(df["camara"].unique())
    fig = Figure(figsize=(4 * n, 4 * len(camaras)))
    ejes = fig.subplots(len(camaras), n, squeeze=False)
    for fila, cam in zip(ejes, camaras):
        g = df[df["camara"] == cam]
        for ax, (_, r) in zip(fila, g.sample(min(n, len(g)), random_state=semilla).iterrows()):
            ax.imshow(Image.open(ruta(r["ruta"])))
            ax.set_title(f"{cam} | {r['ts']:%Y-%m-%d %H:%M}", fontsize=9)
        for ax in fila:
            ax.axis("off")
    fig.tight_layout()
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=80)


def main(config="configs/default.yaml") -> None:
    """Fase 2: índice deduplicado, con cámara asignada, y muestra reproducible."""
    cfg = cargar_config(config)
    df = cargar_indice(cfg["indice"])
    n_antes = len(df)
    df = deduplicar(df)
    print(f"Índice: {n_antes} imágenes | tras deduplicar: {len(df)}")

    imagenes, espacios = leer_coco(cfg["dataset"])
    espacios.to_parquet(cfg["espacios"], index=False)
    print(f"Mapa de espacios: {len(espacios)} cajas -> {cfg['espacios']}")
    gt = resumir_gt(imagenes, espacios)
    df = asignar_camara_gt(df, gt, cfg["camaras"])
    df = df.merge(gt[["archivo", "n_ocup_gt", "ocup_gt"]], on="archivo", how="left")

    print("\n== Espacios anotados por imagen ==")
    print(df["n_total_gt"].value_counts(dropna=False).sort_index().to_string())
    print("\n== Imágenes sin anotaciones (por split y cámara) ==")
    print(pd.crosstab(df.loc[df["n_total_gt"] == 0, "split"],
                      df.loc[df["n_total_gt"] == 0, "camara"]).to_string())

    print("\n== Cámaras (dataset completo) ==")
    resumen = df.groupby("camara").agg(
        imagenes=("ruta", "size"), desde=("ts", "min"), hasta=("ts", "max"),
        dias=("ts", lambda s: s.dt.date.nunique()), ocup_media_gt=("ocup_gt", "mean"))
    print(resumen.to_string())
    if (df["camara"] == "?").any():
        print(f"\nAviso: {(df['camara'] == '?').sum()} imágenes con camara == '?'. Revísalas.")

    # Sin espacios anotados no hay etiquetas ni mapa para el filtro de la fase 3
    # (en cam_28 son los días 28 y 29 de diciembre, con un encuadre distinto).
    sin_anotar = df["n_total_gt"] == 0
    print(f"\nSe excluyen de la muestra {sin_anotar.sum()} imágenes sin espacios anotados.")
    muestra = muestrear(df[~sin_anotar], cfg["muestra_n"], semilla=cfg["semilla"])
    cfg["muestra"].parent.mkdir(parents=True, exist_ok=True)
    muestra.to_parquet(cfg["muestra"], index=False)
    print(f"\nMuestra: {len(muestra)} imágenes -> {cfg['muestra']}")
    print(pd.crosstab(muestra["ts"].dt.to_period("M"), muestra["camara"]).to_string())

    figura = carpeta_fase(cfg, 2) / "camaras.png"
    figura_camaras(muestra, figura, semilla=cfg["semilla"])
    print(f"\nFigura de control: {figura}")
    print("Para verla: uv run python -m ocupacion_estacionamientos.visor 2")


if __name__ == "__main__":
    main(*sys.argv[1:])