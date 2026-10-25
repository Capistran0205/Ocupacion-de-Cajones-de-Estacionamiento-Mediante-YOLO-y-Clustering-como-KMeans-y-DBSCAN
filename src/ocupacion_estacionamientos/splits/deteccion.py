"""Fase 3a: detección de vehículos con YOLO preentrenado en COCO.

Uso (la primera vez descarga los pesos):
    uv run python -m ocupacion_estacionamientos.splits.deteccion [n_imagenes] [configs/default.yaml]
Con `n_imagenes` procesa solo n imágenes de la muestra, repartidas entre cámaras (prueba de tiempo).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ocupacion_estacionamientos.config import cargar_config, cargar_muestra, ruta

COLS = ["ruta", "x1", "y1", "x2", "y2", "conf", "cls"]


def procesadas(carpeta) -> set:
    """Rutas que ya pasaron por YOLO (con o sin detecciones)."""
    partes = sorted(Path(carpeta).glob("parte_*.parquet"))
    return set().union(*(pd.read_parquet(p, columns=["ruta"])["ruta"] for p in partes))


def recortes(ancho: int, alto: int, n: int, solape: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Esquinas (x0, y0, x1, y1) de una rejilla n×n de recortes que se solapan en `solape`."""
    lx, ly = round(ancho / (n - (n - 1) * solape)), round(alto / (n - (n - 1) * solape))
    xs = np.linspace(0, ancho - lx, n).round().astype(int)
    ys = np.linspace(0, alto - ly, n).round().astype(int)
    return [(x, y, x + lx, y + ly) for y in ys for x in xs]


def predecir(model, rutas, imgsz=640, conf=0.25, clases=(2, 7), mosaico=0, iou_fusion=0.5) -> list:
    """Filas [ruta, x1, y1, x2, y2, conf, cls] de las detecciones de `rutas`.
    Con `mosaico=n`, además de la imagen completa corre YOLO sobre una rejilla n×n de recortes
    solapados; cada recorte se amplía a `imgsz`, así que los autos pequeños (como los de cam_100,
    vistos desde arriba) se ven más grandes. Las cajas se unen con NMS sin distinguir clase.
    Una imagen sin detecciones queda como una fila con coordenadas vacías."""
    import cv2
    import torch
    from torchvision.ops import nms

    clases = list(clases) if clases else None
    entradas, origen = [], []  # origen: (índice de imagen, desplazamiento x, desplazamiento y)
    for i, r in enumerate(rutas):
        img = cv2.imread(str(ruta(r)))
        entradas.append(img)
        origen.append((i, 0, 0))
        if mosaico:
            for x0, y0, x1, y1 in recortes(img.shape[1], img.shape[0], mosaico):
                entradas.append(img[y0:y1, x0:x1])
                origen.append((i, x0, y0))
    resultados = model.predict(entradas, imgsz=imgsz, conf=conf, classes=clases, device="cpu", verbose=False)

    cajas = [[] for _ in rutas]
    for (i, dx, dy), res in zip(origen, resultados):
        b = res.boxes
        cajas[i] += [[x1 + dx, y1 + dy, x2 + dx, y2 + dy, c, k] for (x1, y1, x2, y2), c, k
                     in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())]
    filas = []
    for r, c in zip(rutas, cajas):
        if mosaico and c:
            t = torch.tensor(c)
            c = t[nms(t[:, :4], t[:, 4], iou_fusion)].tolist()
        filas += [[r, *caja] for caja in c] or [[r] + [np.nan] * 6]
    return filas


def detectar(rutas, salida, modelo="yolo11n.pt", lote=16, **params) -> int:
    """Corre YOLO por lotes y guarda un parquet por lote. Se puede interrumpir y reanudar:
    solo procesa las rutas que aún no están en `salida`. `params` va a `predecir`
    (imgsz, conf, clases, mosaico). Devuelve el número de imágenes procesadas en esta llamada."""
    from ultralytics import YOLO  # import diferido: tarda varios segundos

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    hechas = procesadas(salida)
    pendientes = [r for r in rutas if r not in hechas]
    if not pendientes:
        return 0
    model = YOLO(modelo)
    inicio = len(list(salida.glob("parte_*.parquet")))
    for j, i in enumerate(range(0, len(pendientes), lote)):
        filas = predecir(model, pendientes[i:i + lote], **params)
        pd.DataFrame(filas, columns=COLS).to_parquet(salida / f"parte_{inicio + j:05d}.parquet", index=False)
    return len(pendientes)


def cargar_detecciones(carpeta) -> pd.DataFrame:
    """Una fila por vehículo detectado (sin las filas de imágenes vacías)."""
    partes = sorted(Path(carpeta).glob("parte_*.parquet"))
    if not partes:
        return pd.DataFrame(columns=COLS)
    det = pd.concat([pd.read_parquet(p) for p in partes], ignore_index=True)
    det = det.dropna(subset=["conf"]).reset_index(drop=True)
    det["cls"] = det["cls"].astype(int)
    return det


def main(n=None, config="configs/default.yaml") -> None:
    cfg = cargar_config(config)
    muestra = cargar_muestra(cfg)
    if n:  # prueba: las primeras n repartidas por igual entre cámaras
        muestra = muestra.groupby("camara").head(-(-int(n) // muestra["camara"].nunique()))
    rutas = muestra["ruta"].tolist()
    y = cfg["yolo"]
    t0 = time.perf_counter()
    hechas = detectar(rutas, cfg["detecciones"], modelo=str(ruta(y["modelo"])), imgsz=y["imgsz"],
                      conf=y["conf"], clases=y["clases"], mosaico=y.get("mosaico", 0))
    t = time.perf_counter() - t0
    if hechas:
        print(f"{hechas} imágenes en {t:.1f} s ({t / hechas:.3f} s por imagen, incluye cargar el modelo)")
    else:
        print("Nada pendiente: todas las imágenes pedidas ya estaban procesadas.")
    print(f"Detecciones en {cfg['detecciones']}: {len(procesadas(cfg['detecciones']))} imágenes procesadas")


if __name__ == "__main__":
    main(*sys.argv[1:])
