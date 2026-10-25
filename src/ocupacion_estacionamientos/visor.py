"""Visor de resultados por fase con matplotlib: una ventana por cada figura o tabla guardada.

Uso:
    uv run python -m ocupacion_estacionamientos.visor          # todas las fases
    uv run python -m ocupacion_estacionamientos.visor 2 3      # solo esas fases
En un notebook:
    from ocupacion_estacionamientos.visor import mostrar; mostrar(3)

Cada fase guarda sus figuras (.png) y tablas (.csv) en `resultados/faseN/` (ver `carpeta_fase`).
El visor encuentra esas carpetas solo, así que las fases nuevas aparecen sin tocar este archivo.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from ocupacion_estacionamientos.config import cargar_config

TITULOS = {
    2: "Índice, cámaras y muestra",
    3: "Detección con YOLO y validación",
    4: "Características por imagen",
    5: "K-Means vs. DBSCAN",
    6: "Resultados y artículo",
}
MAX_FILAS = 30
MAX_ANCHO, MAX_ALTO = 16, 9  # pulgadas


def carpetas_fase(resultados: Path) -> dict[int, Path]:
    return {int(p.name[4:]): p for p in resultados.glob("fase*")
            if p.is_dir() and p.name[4:].isdigit()}


def ver_imagen(png: Path, titulo: str):
    img = Image.open(png)
    ancho, alto = img.width / 100, img.height / 100
    escala = min(MAX_ANCHO / ancho, MAX_ALTO / alto, 1)
    fig, ax = plt.subplots(figsize=(ancho * escala, alto * escala + 0.4))
    ax.imshow(img)
    ax.axis("off")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    return fig


def _formatear(col: pd.Series) -> pd.Series:
    """Sin decimales si toda la columna es entera (conteos); si no, con 3 decimales."""
    if pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(col):
        return col.astype(str)
    fmt = "{:.0f}" if (col.dropna() % 1 == 0).all() else "{:.3f}"
    return col.map(lambda v: "—" if pd.isna(v) else fmt.format(v))


def ver_tabla(csv: Path, titulo: str):
    df = pd.read_csv(csv).rename(columns=lambda c: "" if c.startswith("Unnamed") else c)
    if len(df) > MAX_FILAS:
        titulo += f"  (primeras {MAX_FILAS} de {len(df)} filas)"
        df = df.head(MAX_FILAS)
    celdas = df.apply(_formatear)
    fig, ax = plt.subplots(figsize=(min(1.1 * len(df.columns) + 1, MAX_ANCHO), 0.35 * len(df) + 1.4))
    ax.axis("off")
    tabla = ax.table(cellText=celdas.values, colLabels=[c.replace("_", "\n") for c in df.columns],
                     loc="center", cellLoc="right")
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1, 1.4)
    for (fila, _), celda in tabla.get_celld().items():
        if fila == 0:
            celda.set_height(celda.get_height() * 2)
            celda.set_text_props(weight="bold")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    return fig


def mostrar(*fases, config="configs/default.yaml") -> None:
    """Abre las figuras y tablas de las fases pedidas (todas si no se indica ninguna)."""
    cfg = cargar_config(config)
    carpetas = carpetas_fase(cfg["resultados"])
    for n in [int(f) for f in fases] or sorted(carpetas):
        archivos = sorted(carpetas[n].glob("*.csv")) + sorted(carpetas[n].glob("*.png")) if n in carpetas else []
        if not archivos:
            print(f"Fase {n}: sin resultados en {cfg['resultados'] / f'fase{n}'}")
            continue
        for a in archivos:
            titulo = f"Fase {n} · {TITULOS.get(n, '')} — {a.name}"
            (ver_tabla if a.suffix == ".csv" else ver_imagen)(a, titulo)
            print(f"Fase {n}: {a.name}")
    plt.show()


if __name__ == "__main__":
    mostrar(*sys.argv[1:])
