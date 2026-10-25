"""Fase 3b: etiquetas del dataset, filtro por cajas de espacios y validación de YOLO.

Uso (después de la detección):
    uv run python -m ocupacion_estacionamientos.estacionamiento.evaluacion [configs/default.yaml]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from ocupacion_estacionamientos.config import carpeta_fase, cargar_config, cargar_muestra, ruta
from ocupacion_estacionamientos.splits.deteccion import cargar_detecciones, procesadas


def leer_coco(raiz, splits=("train", "valid", "test")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lee `<raiz>/<split>/_annotations.coco.json` (export COCO de Roboflow).
    Devuelve (imagenes, espacios): una fila por imagen y una por espacio anotado (caja en x1..y2).
    Identifica las clases por nombre ("occupied" / "empty"), sin depender de los ids."""
    imagenes, espacios = [], []
    for split in splits:
        js = Path(raiz) / split / "_annotations.coco.json"
        if not js.exists():
            continue
        coco = json.loads(js.read_text(encoding="utf-8"))
        ocup = {c["id"] for c in coco["categories"] if "occupied" in c["name"].lower()}
        vacio = {c["id"] for c in coco["categories"] if "empty" in c["name"].lower()}
        nombre = {im["id"]: im["file_name"] for im in coco["images"]}
        imagenes += [{"archivo": n, "split_gt": split} for n in nombre.values()]
        for a in coco["annotations"]:
            if a["category_id"] not in ocup | vacio:
                continue
            x, y, w, h = a["bbox"]
            espacios.append({"archivo": nombre[a["image_id"]], "x1": x, "y1": y,
                             "x2": x + w, "y2": y + h, "ocupado_gt": a["category_id"] in ocup})
    espacios = pd.DataFrame(espacios)
    espacios.insert(1, "espacio", espacios.groupby("archivo").cumcount())
    return pd.DataFrame(imagenes), espacios


def resumir_gt(imagenes: pd.DataFrame, espacios: pd.DataFrame) -> pd.DataFrame:
    """Una fila por imagen con los conteos etiquetados. Sin espacios anotados -> ocup_gt vacío."""
    c = espacios.groupby("archivo")["ocupado_gt"].agg(n_ocup_gt="sum", n_total_gt="size")
    gt = imagenes.join(c, on="archivo")
    gt[["n_ocup_gt", "n_total_gt"]] = gt[["n_ocup_gt", "n_total_gt"]].fillna(0).astype(int)
    gt["n_vacio_gt"] = gt["n_total_gt"] - gt["n_ocup_gt"]
    gt["ocup_gt"] = gt["n_ocup_gt"] / gt["n_total_gt"].replace(0, np.nan)
    return gt


def construir_gt(raiz, splits=("train", "valid", "test")) -> pd.DataFrame:
    return resumir_gt(*leer_coco(raiz, splits))


def emparejar(det: pd.DataFrame, espacios: pd.DataFrame) -> pd.DataFrame:
    """Filtro por cajas de espacios. Cada detección se asigna al espacio cuya caja contiene su
    centro; como las cajas se solapan, si varias lo contienen gana la de centro más cercano.
    Devuelve `det` con `archivo` y `espacio` (vacío si la detección cae fuera de todo espacio)."""
    d = det.reset_index(drop=True)
    d = d.assign(archivo=d["ruta"].map(lambda r: Path(r).name),
                 cx=(d["x1"] + d["x2"]) / 2, cy=(d["y1"] + d["y2"]) / 2)
    m = (d[["archivo", "cx", "cy"]].reset_index(names="det")
         .merge(espacios[["archivo", "espacio", "x1", "y1", "x2", "y2"]], on="archivo"))
    m = m[m["cx"].between(m["x1"], m["x2"]) & m["cy"].between(m["y1"], m["y2"])]
    m = m.assign(dist=np.hypot(m["cx"] - (m["x1"] + m["x2"]) / 2, m["cy"] - (m["y1"] + m["y2"]) / 2))
    d["espacio"] = m.loc[m.groupby("det")["dist"].idxmin()].set_index("det")["espacio"]
    return d.drop(columns=["cx", "cy"])


def asignar_a_espacios(det: pd.DataFrame, espacios: pd.DataFrame) -> pd.DataFrame:
    """Ocupación por espacio tras el filtro: un espacio está ocupado si tiene al menos una
    detección asignada (ver `emparejar`); las detecciones fuera de todo espacio se descartan.
    `espacios` debe traer solo las imágenes procesadas (una imagen sin detecciones = todo vacío).
    Devuelve `espacios` con la columna `ocupado_pred`."""
    d = emparejar(det, espacios).dropna(subset=["espacio"])
    elegidos = d[["archivo", "espacio"]].astype({"espacio": int}).drop_duplicates()
    out = espacios.merge(elegidos, on=["archivo", "espacio"], how="left", indicator=True)
    out["ocupado_pred"] = out.pop("_merge") == "both"
    return out


def validar_conteo(muestra: pd.DataFrame, det: pd.DataFrame, espacios: pd.DataFrame,
                   por: str = "camara") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara YOLO con las etiquetas en las imágenes de `muestra` que tienen espacios anotados.
    - Por imagen: vehículos detectados sin filtrar (n_yolo) y espacios ocupados tras el filtro
      (n_ocup_pred), ambos contra los espacios ocupados etiquetados (n_ocup_gt).
    - Por espacio: exactitud, precisión, exhaustividad y F1 de la clase "ocupado".
    Devuelve (tabla resumen, predicción por espacio)."""
    base = muestra.assign(archivo=muestra["ruta"].map(lambda r: Path(r).name))
    con_mapa = base["archivo"].isin(espacios["archivo"])
    if (~con_mapa).any():
        print(f"Aviso: {(~con_mapa).sum()} imágenes sin espacios anotados; se excluyen.")
    base = base[con_mapa]
    det = det[det["ruta"].isin(base["ruta"])]
    pred = asignar_a_espacios(det, espacios[espacios["archivo"].isin(base["archivo"])])
    pred = pred.merge(base[["archivo", por]], on="archivo")

    img = pred.groupby("archivo").agg(n_ocup_gt=("ocupado_gt", "sum"), n_ocup_pred=("ocupado_pred", "sum"))
    img["n_yolo"] = det.groupby(det["ruta"].map(lambda r: Path(r).name)).size()
    img = base.set_index("archivo")[[por]].join(img).fillna({"n_yolo": 0})

    def resumen(g, p):
        err, err_bruto = g["n_ocup_pred"] - g["n_ocup_gt"], g["n_yolo"] - g["n_ocup_gt"]
        tp = (p["ocupado_pred"] & p["ocupado_gt"]).sum()
        prec, rec = tp / max(p["ocupado_pred"].sum(), 1), tp / max(p["ocupado_gt"].sum(), 1)
        return pd.Series({
            "n_imagenes": len(g),
            "MAE_sin_filtro": err_bruto.abs().mean(), "sesgo_sin_filtro": err_bruto.mean(),
            "MAE": err.abs().mean(), "sesgo": err.mean(),
            "pearson_r": g["n_ocup_pred"].corr(g["n_ocup_gt"]),
            "exactitud_espacio": (p["ocupado_pred"] == p["ocupado_gt"]).mean(),
            "precision_ocupado": prec, "recall_ocupado": rec,
            "f1_ocupado": 2 * prec * rec / max(prec + rec, 1e-9),
        })

    tabla = pd.DataFrame({k: resumen(g, pred[pred[por] == k]) for k, g in img.groupby(por)}).T
    tabla.loc["TOTAL"] = resumen(img, pred)
    return tabla, pred


def figura_filtro(muestra: pd.DataFrame, det: pd.DataFrame, pred: pd.DataFrame, salida,
                  semilla: int = 42) -> None:
    """Una imagen por cámara: espacios ocupados (rojo) y vacíos (verde) según el filtro,
    detecciones asignadas (centro azul) y descartadas (centro amarillo)."""
    muestra = muestra[muestra["ruta"].map(lambda r: Path(r).name).isin(pred["archivo"])]
    elegidas = muestra.groupby("camara").sample(1, random_state=semilla)
    fig = Figure(figsize=(6 * len(elegidas), 6))
    for ax, (_, r) in zip(fig.subplots(1, len(elegidas), squeeze=False)[0], elegidas.iterrows()):
        archivo = Path(r["ruta"]).name
        ax.imshow(Image.open(ruta(r["ruta"])))
        esp = pred[pred["archivo"] == archivo]
        for _, e in esp.iterrows():
            ax.add_patch(Rectangle((e["x1"], e["y1"]), e["x2"] - e["x1"], e["y2"] - e["y1"], fill=False,
                                   edgecolor="red" if e["ocupado_pred"] else "lime", linewidth=1))
        d = det[det["ruta"] == r["ruta"]]
        cx, cy = (d["x1"] + d["x2"]) / 2, (d["y1"] + d["y2"]) / 2
        dentro = (cx.values[:, None] >= esp["x1"].values) & (cx.values[:, None] <= esp["x2"].values) \
            & (cy.values[:, None] >= esp["y1"].values) & (cy.values[:, None] <= esp["y2"].values)
        en_espacio = dentro.any(axis=1)
        ax.scatter(cx[en_espacio], cy[en_espacio], s=12, c="deepskyblue")
        ax.scatter(cx[~en_espacio], cy[~en_espacio], s=12, c="yellow")
        ax.set_title(f"{r['camara']} | {r['ts']:%Y-%m-%d %H:%M} | YOLO {len(d)} -> ocupados "
                     f"{esp['ocupado_pred'].sum()} (GT {esp['ocupado_gt'].sum()})", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=90)


def main(config="configs/default.yaml") -> None:
    cfg = cargar_config(config)
    muestra = cargar_muestra(cfg)
    muestra = muestra[muestra["ruta"].isin(procesadas(cfg["detecciones"]))]
    print(f"Imágenes de la muestra ya procesadas por YOLO: {len(muestra)}")
    det = cargar_detecciones(cfg["detecciones"])
    espacios = pd.read_parquet(cfg["espacios"])

    tabla, pred = validar_conteo(muestra, det, espacios)
    print("\n== Validación del detector (por cámara) ==")
    print(tabla.round(3).to_string())
    salida = carpeta_fase(cfg, 3)
    tabla.to_csv(salida / "validacion.csv")
    pred.to_parquet(cfg["espacios_pred"], index=False)
    figura_filtro(muestra, det, pred, salida / "filtro.png")
    print(f"\nPredicción por espacio: {cfg['espacios_pred']}")
    print(f"Tabla y figura en {salida}. Para verlas: uv run python -m ocupacion_estacionamientos.visor 3")


if __name__ == "__main__":
    main(*sys.argv[1:])
