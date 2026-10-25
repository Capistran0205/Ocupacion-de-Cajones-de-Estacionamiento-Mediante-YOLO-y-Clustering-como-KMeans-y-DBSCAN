"""Fase 3 (ajuste): compara configuraciones de YOLO antes de fijar la del pipeline.

Uso:
    uv run python -m ocupacion_estacionamientos.splits.comparar_detectores [n_por_vista] [configs/default.yaml]

Se evalúa sobre un conjunto de desarrollo de imágenes que NO están en la muestra, para no elegir
la configuración mirando las mismas imágenes con las que luego se valida y se agrupa.
Las detecciones de cada configuración se guardan en data/interim/det_desarrollo/ y se reutilizan.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ocupacion_estacionamientos.config import carpeta_fase, cargar_config, ruta
from ocupacion_estacionamientos.estacionamiento.caracteristicas import asignar_vista
from ocupacion_estacionamientos.estacionamiento.evaluacion import validar_conteo
from ocupacion_estacionamientos.ocupacion.data import cargar_indice, deduplicar
from ocupacion_estacionamientos.splits.deteccion import COLS, predecir

CONFIGS = {
    "n 640 (actual)":       dict(modelo="yolo11n.pt", imgsz=640),
    "n 640 conf 0.10":      dict(modelo="yolo11n.pt", imgsz=640, conf=0.10),
    "n 1280":               dict(modelo="yolo11n.pt", imgsz=1280),
    "n mosaico 2×2":        dict(modelo="yolo11n.pt", imgsz=640, mosaico=2),
    "n mosaico 3×3":        dict(modelo="yolo11n.pt", imgsz=640, mosaico=3),
    "s 1280":               dict(modelo="yolo11s.pt", imgsz=1280),
    "s 1280 conf 0.10":     dict(modelo="yolo11s.pt", imgsz=1280, conf=0.10),
    "s mosaico 3×3":        dict(modelo="yolo11s.pt", imgsz=640, mosaico=3),
    "m 1280":               dict(modelo="yolo11m.pt", imgsz=1280),
    "m mosaico 2×2":        dict(modelo="yolo11m.pt", imgsz=640, mosaico=2),
    "n mosaico 3×3 todas":  dict(modelo="yolo11n.pt", imgsz=640, mosaico=3, clases=None),
}
BARRA, TIEMPO = "#2a78d6", "#898781"
TINTA, TENUE, GRID, EJE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def conjunto_desarrollo(cfg: dict, n_por_vista: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Imágenes con espacios anotados que no están en la muestra, `n_por_vista` por vista."""
    idx = deduplicar(cargar_indice(cfg["indice"]))
    idx["archivo"] = idx["ruta"].map(lambda r: Path(r).name)
    espacios = pd.read_parquet(cfg["espacios"])
    idx["camara"] = idx["archivo"].map(espacios.groupby("archivo").size()).map(cfg["camaras"])
    muestra = pd.read_parquet(cfg["muestra"])
    idx = idx[idx["camara"].notna() & ~idx["archivo"].isin(muestra["archivo"])]
    idx = asignar_vista(idx, espacios)
    return idx.groupby("vista").sample(n_por_vista, random_state=cfg["semilla"]), espacios


def correr(nombre: str, params: dict, rutas: list, carpeta: Path) -> tuple[pd.DataFrame, float]:
    """Detecciones de una configuración (en caché) y segundos por imagen."""
    archivo = carpeta / (re.sub(r"[^\w]+", "_", nombre).strip("_") + ".parquet")
    if archivo.exists():
        guardado = pd.read_parquet(archivo)
        if set(guardado["ruta"]) == set(rutas):
            return guardado.drop(columns="s_img"), float(guardado["s_img"].iloc[0])
    from ultralytics import YOLO

    params = dict(params)
    model = YOLO(str(ruta("modelos") / params.pop("modelo")))
    predecir(model, rutas[:1], **params)  # calentamiento: no cuenta en el tiempo
    t0 = time.perf_counter()
    filas = sum((predecir(model, rutas[i:i + 8], **params) for i in range(0, len(rutas), 8)), [])
    s_img = (time.perf_counter() - t0) / len(rutas)
    det = pd.DataFrame(filas, columns=COLS)
    carpeta.mkdir(parents=True, exist_ok=True)
    det.assign(s_img=s_img).to_parquet(archivo, index=False)
    return det, s_img


def figura(tabla: pd.DataFrame, salida) -> None:
    """F1 de la clase "ocupado" por vista y tiempo por imagen, una barra por configuración."""
    paneles = [c for c in tabla.columns if c.startswith("F1 ")] + ["s/imagen"]
    fig = Figure(figsize=(3.2 * len(paneles), 0.42 * len(tabla) + 1.6))
    ejes = fig.subplots(1, len(paneles), sharey=True)
    y = np.arange(len(tabla))[::-1]
    for ax, col in zip(ejes, paneles):
        tiempo = col == "s/imagen"
        ax.barh(y, tabla[col], height=0.6, color=TIEMPO if tiempo else BARRA)
        for yi, v in zip(y, tabla[col]):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=7, color=TENUE)
        ax.set_title(col.replace("F1 ", "F1 · "), fontsize=9, color=TINTA)
        ax.set_xlim(0, tabla[col].max() * 1.3 if tiempo else 1.1)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(EJE)
        ax.tick_params(colors=TENUE, labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    ejes[0].set_yticks(y, tabla.index)
    fig.suptitle("Configuraciones de YOLO en el conjunto de desarrollo (F1 de «ocupado» y segundos por imagen)",
                 fontsize=10, color=TINTA)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def main(n_por_vista=30, config="configs/default.yaml") -> None:
    cfg = cargar_config(config)
    dev, espacios = conjunto_desarrollo(cfg, int(n_por_vista))
    print(f"Conjunto de desarrollo: {len(dev)} imágenes fuera de la muestra "
          f"({dev['vista'].value_counts().sort_index().to_dict()})")
    rutas = dev["ruta"].tolist()
    carpeta = cfg["detecciones"].parent / "det_desarrollo"
    filas, detalle = [], []
    for nombre, params in CONFIGS.items():
        det, s_img = correr(nombre, params, rutas, carpeta)
        det = det.dropna(subset=["conf"])
        tabla, _ = validar_conteo(dev, det, espacios, por="vista")
        detalle.append(tabla.assign(config=nombre, s_img=s_img))
        filas.append({"config": nombre, **{f"F1 {v}": tabla.loc[v, "f1_ocupado"] for v in tabla.index},
                      "recall TOTAL": tabla.loc["TOTAL", "recall_ocupado"],
                      "precision TOTAL": tabla.loc["TOTAL", "precision_ocupado"], "s/imagen": s_img})
        print(f"{nombre:<22} F1 total {tabla.loc['TOTAL', 'f1_ocupado']:.3f} | "
              + " ".join(f"{v} {tabla.loc[v, 'f1_ocupado']:.2f}" for v in tabla.index if v != "TOTAL")
              + f" | {s_img:.2f} s/img")

    tabla = pd.DataFrame(filas).set_index("config")
    salida = carpeta_fase(cfg, 3)
    tabla.to_csv(salida / "comparativa_detectores.csv")
    pd.concat(detalle).to_csv(carpeta / "detalle.csv")
    figura(tabla, salida / "comparativa_detectores.png")
    print(f"\nTabla y figura en {salida}. Para verlas: uv run python -m ocupacion_estacionamientos.visor 3")


if __name__ == "__main__":
    main(*sys.argv[1:])
