"""Auditoría rápida del PKLot (export Roboflow de Kaggle).

Uso (desde cualquier carpeta; las rutas se resuelven desde la raíz del proyecto):
    uv run python exploracion_analisis_inicial_dataset/auditoria.py [data/raw/<carpeta-del-dataset>]
Sin argumento usa `dataset` de configs/default.yaml.

Qué hace:
  1. Indexa todas las imágenes y extrae fecha/hora del nombre del archivo.
  2. Revela duplicados (mismo instante (instancias), distinto hash -> augmentations) y fuga entre splits.
  3. Resume distribución por split, mes y hora, y tamaños de imagen.
  4. Lista qué tipo de archivos de etiquetas hay y guarda el índice en `indice` del config.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from ocupacion_estacionamientos.config import RAIZ, cargar_config, ruta

# Acepta "_jpg.rf.<hash>.jpg" (original) y "_jpg_rf_<hash>.jpg" (nombres sanitizados)
PAT = re.compile(
    r"^(?P<fecha>\d{4}-\d{2}-\d{2})_(?P<h>\d{2})_(?P<m>\d{2})_(?P<s>\d{2})"
    r"_jpg[._]rf[._](?P<hash>[0-9a-f]+)\.jpg$"
)
SPLITS = {"train", "valid", "test"}


def split_de(path: Path, raiz: Path) -> str:
    partes = set(path.relative_to(raiz).parts)
    return next(iter(partes & SPLITS), "?")


def relativa(p: Path) -> str:
    """Ruta relativa a la raíz del proyecto, para que el índice no dependa de la máquina."""
    return str(p.relative_to(RAIZ)) if p.is_relative_to(RAIZ) else str(p)


def main(raiz: Path, indice: Path) -> None:
    imgs = sorted(raiz.rglob("*.jpg"))
    filas, sin_patron = [], []
    for p in imgs:
        m = PAT.match(p.name)
        if not m:
            sin_patron.append(p.name)
            continue
        ts = pd.Timestamp(f"{m['fecha']} {m['h']}:{m['m']}:{m['s']}")
        filas.append({"ruta": relativa(p), "split": split_de(p, raiz), "ts": ts, "hash": m["hash"]})
    df = pd.DataFrame(filas)
    print(f"Imágenes .jpg: {len(imgs)} | con patrón fecha_hora: {len(df)} | sin patrón: {len(sin_patron)}")
    if sin_patron:
        print("  ejemplos sin patrón:", sin_patron[:3])
    if df.empty:
        return

    print("\n== Por split ==")
    print(df["split"].value_counts().to_string())

    print("\n== Duplicados por instante (augmentations) ==")
    por_ts = df.groupby("ts").size()
    print(f"instantes (instancias) únicos: {por_ts.size} | archivos: {len(df)} | instantes repetidos: {(por_ts > 1).sum()}")
    splits_por_ts = df.groupby("ts")["split"].nunique()
    print(f"instantes presentes en más de un split (fuga): {(splits_por_ts > 1).sum()}")

    print("\n== Rango temporal ==")
    print(df["ts"].min(), "->", df["ts"].max())
    print("por mes:\n" + df["ts"].dt.to_period("M").value_counts().sort_index().to_string())
    print("por hora:\n" + df["ts"].dt.hour.value_counts().sort_index().to_string())

    print("\n== Tamaños (muestra de 300) ==")
    muestra = df["ruta"].sample(min(300, len(df)), random_state=0)
    print(Counter(Image.open(ruta(r)).size for r in muestra).most_common(5))

    print("\n== Archivos que no son .jpg (etiquetas, etc.) ==")
    otros = Counter(p.suffix for p in raiz.rglob("*") if p.is_file() and p.suffix != ".jpg")
    print(dict(otros))

    indice.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(indice, index=False)
        print(f"\nÍndice guardado en {indice}")
    except ImportError:  # pyarrow ausente
        df.to_csv(indice.with_suffix(".csv"), index=False)
        print(f"\nÍndice guardado en {indice.with_suffix('.csv')}")


if __name__ == "__main__":
    cfg = cargar_config()
    main(ruta(sys.argv[1]) if len(sys.argv) > 1 else cfg["dataset"], cfg["indice"])