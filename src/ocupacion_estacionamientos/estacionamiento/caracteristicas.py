"""Fase 4: características por imagen para el clustering.

Uso (después de la detección de la fase 3):
    uv run python -m ocupacion_estacionamientos.estacionamiento.caracteristicas [configs/default.yaml]

Todo se mide sobre los espacios anotados (filtro por cajas de la fase 3), así que la ocupación
queda acotada entre 0 y 1. Las etiquetas (`ocup_gt`, `n_ocup_gt`) se guardan junto a las
características solo como referencia para evaluar en la fase 5; no forman parte de ningún conjunto.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from ocupacion_estacionamientos.config import carpeta_fase, cargar_config, cargar_muestra
from ocupacion_estacionamientos.estacionamiento.evaluacion import emparejar
from ocupacion_estacionamientos.splits.deteccion import cargar_detecciones, procesadas

REJILLA = (4, 4)
COLS_OCUP = ["n_ocup", "ocup_rel", "conf_media", "area_media"]
COLS_ESPACIAL = [f"c{i}" for i in range(REJILLA[0] * REJILLA[1])]
COLS_HORA = ["hora_sin", "hora_cos"]
COLS_DIA = ["dia_sin", "dia_cos"]
CONJUNTOS = {
    "A_ocupacion_espacial": COLS_OCUP + COLS_ESPACIAL,
    "B_con_hora": COLS_OCUP + COLS_ESPACIAL + COLS_HORA,
    "C_con_hora_y_dia": COLS_OCUP + COLS_ESPACIAL + COLS_HORA + COLS_DIA,
}

# Paleta de referencia (skill dataviz): serie 1 = predicho, serie 2 = real
PREDICHO, REAL = "#2a78d6", "#eb6834"
TINTA, TENUE, GRID, EJE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SECUENCIAL = LinearSegmentedColormap.from_list(
    "azul", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def asignar_vista(idx: pd.DataFrame, espacios: pd.DataFrame) -> pd.DataFrame:
    """Encuadre de la cámara. cam_28 se movió y tiene dos juegos de cajas sin ninguna en común:
    cada juego distinto dentro de una cámara es una vista (`cam_28_v1`, `cam_28_v2`, por fecha).
    Las cámaras con un solo juego de cajas conservan su nombre."""
    esp = espacios[espacios["archivo"].isin(idx["archivo"])]
    firma = (esp.round({"x1": 0, "y1": 0, "x2": 0, "y2": 0})
             .groupby("archivo")[["x1", "y1", "x2", "y2"]]
             .apply(lambda g: hash(tuple(sorted(map(tuple, g.to_numpy()))))))
    idx = idx.assign(_firma=idx["archivo"].map(firma))
    inicio = idx.groupby(["camara", "_firma"])["ts"].min().reset_index()
    inicio["_k"] = inicio.groupby("camara")["ts"].rank(method="first").astype(int)
    inicio["_n"] = inicio.groupby("camara")["_k"].transform("max")
    inicio["vista"] = np.where(inicio["_n"] > 1, inicio["camara"] + "_v" + inicio["_k"].astype(str),
                               inicio["camara"])
    return idx.merge(inicio[["camara", "_firma", "vista"]], on=["camara", "_firma"]).drop(columns="_firma")


def construir_features(idx: pd.DataFrame, det: pd.DataFrame, espacios: pd.DataFrame,
                       ancho: int = 640, alto: int = 640, rejilla=REJILLA) -> pd.DataFrame:
    """Una fila por imagen. `idx` necesita: ruta, archivo, ts. `det`: detecciones de YOLO.
    `espacios`: mapa de espacios de la fase 2."""
    esp = espacios[espacios["archivo"].isin(idx["archivo"])]
    d = emparejar(det[det["ruta"].isin(idx["ruta"])], esp).dropna(subset=["espacio"])
    d["area"] = (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]) / (ancho * alto)
    ocupados = (d[["archivo", "espacio"]].astype({"espacio": int}).drop_duplicates()
                .merge(esp, on=["archivo", "espacio"]))

    f = idx.set_index("archivo")
    f["n_espacios"] = esp.groupby("archivo").size()
    f["n_ocup"] = ocupados.groupby("archivo").size()
    f = f.join(d.groupby("archivo").agg(conf_media=("conf", "mean"), area_media=("area", "mean")))
    f[["n_ocup", "conf_media", "area_media"]] = f[["n_ocup", "conf_media", "area_media"]].fillna(0)
    f["ocup_rel"] = f["n_ocup"] / f["n_espacios"]

    # Rejilla espacial: fracción de los espacios ocupados que cae en cada celda
    gx = np.minimum(((ocupados["x1"] + ocupados["x2"]) / 2 / ancho * rejilla[0]).astype(int), rejilla[0] - 1)
    gy = np.minimum(((ocupados["y1"] + ocupados["y2"]) / 2 / alto * rejilla[1]).astype(int), rejilla[1] - 1)
    celdas = pd.crosstab(ocupados["archivo"], gy * rejilla[0] + gx)
    celdas = celdas.reindex(columns=range(rejilla[0] * rejilla[1]), fill_value=0)
    celdas = celdas.div(celdas.sum(axis=1), axis=0)
    celdas.columns = [f"c{c}" for c in celdas.columns]
    f = f.join(celdas)
    f[celdas.columns] = f[celdas.columns].fillna(0)

    # Tiempo cíclico
    h = f["ts"].dt.hour + f["ts"].dt.minute / 60
    dia = f["ts"].dt.day_of_week
    f["hora_sin"], f["hora_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["dia_sin"], f["dia_cos"] = np.sin(2 * np.pi * dia / 7), np.cos(2 * np.pi * dia / 7)
    return f.reset_index()


def _ejes(ax) -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
    ax.tick_params(colors=TENUE, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _paneles(n: int, titulo: str, alto: float = 3.2):
    fig = Figure(figsize=(4.2 * n, alto + 0.8))
    ejes = fig.subplots(1, n, squeeze=False)[0]
    fig.suptitle(titulo, fontsize=11, color=TINTA)
    return fig, ejes


def figura_histogramas(f: pd.DataFrame, salida) -> None:
    """Punto de control del plan: distribución de la ocupación predicha frente a la real, por vista."""
    vistas = sorted(f["vista"].unique())
    fig, ejes = _paneles(len(vistas), "Ocupación relativa por imagen: predicha (YOLO + filtro) vs. real")
    bins = np.linspace(0, 1, 21)
    for ax, v in zip(ejes, vistas):
        g = f[f["vista"] == v]
        ax.hist(g["ocup_rel"], bins=bins, histtype="step", linewidth=2, color=PREDICHO, label="Predicha")
        ax.hist(g["ocup_gt"].dropna(), bins=bins, histtype="step", linewidth=2, color=REAL, label="Real")
        ax.set_title(f"{v} (n={len(g)})", fontsize=10, color=TINTA)
        ax.set_xlabel("Ocupación (fracción de espacios)", fontsize=8, color=TENUE)
        _ejes(ax)
    ejes[0].set_ylabel("Imágenes", fontsize=8, color=TENUE)
    ejes[0].legend(frameon=False, fontsize=8, labelcolor=TENUE)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def figura_por_hora(f: pd.DataFrame, salida) -> None:
    """Ocupación media por hora del día: el patrón temporal que deberían capturar los clusters."""
    vistas = sorted(f["vista"].unique())
    fig, ejes = _paneles(len(vistas), "Ocupación media por hora del día")
    for ax, v in zip(ejes, vistas):
        g = f[f["vista"] == v].groupby(f["ts"].dt.hour)[["ocup_rel", "ocup_gt"]].mean()
        ax.plot(g.index, g["ocup_rel"], color=PREDICHO, linewidth=2, label="Predicha")
        ax.plot(g.index, g["ocup_gt"], color=REAL, linewidth=2, label="Real")
        ax.set_title(v, fontsize=10, color=TINTA)
        ax.set_ylim(0, 1)
        ax.set_xlim(5, 21)
        ax.set_xlabel("Hora", fontsize=8, color=TENUE)
        _ejes(ax)
    ejes[0].set_ylabel("Ocupación media", fontsize=8, color=TENUE)
    ejes[0].legend(frameon=False, fontsize=8, labelcolor=TENUE)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def figura_rejilla(f: pd.DataFrame, salida) -> None:
    """Rejilla espacial media: en qué zonas de la imagen caen los espacios ocupados."""
    vistas = sorted(f["vista"].unique())
    fig, ejes = _paneles(len(vistas), "Rejilla 4×4: fracción media de espacios ocupados por celda", alto=3.6)
    for ax, v in zip(ejes, vistas):
        m = f.loc[f["vista"] == v, COLS_ESPACIAL].mean().to_numpy().reshape(REJILLA[1], REJILLA[0])
        im = ax.imshow(m, cmap=SECUENCIAL, vmin=0, vmax=max(m.max(), 1e-9))
        for (i, j), val in np.ndenumerate(m):
            if val > 0:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if val > 0.6 * m.max() else TINTA)
        ax.set_title(v, fontsize=10, color=TINTA)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7, colors=TENUE)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def main(config="configs/default.yaml") -> None:
    cfg = cargar_config(config)
    muestra = cargar_muestra(cfg)
    falta = ~muestra["ruta"].isin(procesadas(cfg["detecciones"]))
    if falta.any():
        print(f"Aviso: {falta.sum()} imágenes de la muestra sin pasar por YOLO; se excluyen "
              "(corre la fase 3a completa).")
    muestra = muestra[~falta]
    espacios = pd.read_parquet(cfg["espacios"])

    muestra = asignar_vista(muestra, espacios)
    f = construir_features(muestra, cargar_detecciones(cfg["detecciones"]), espacios)
    cfg["features"].parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(cfg["features"], index=False)
    print(f"Características: {len(f)} imágenes × {len(CONJUNTOS['C_con_hora_y_dia'])} columnas -> {cfg['features']}")

    resumen = f.groupby("vista").agg(
        camara=("camara", "first"), imagenes=("archivo", "size"),
        desde=("ts", "min"), hasta=("ts", "max"),
        ocup_rel_media=("ocup_rel", "mean"), ocup_gt_media=("ocup_gt", "mean"),
        pct_sin_ocupados=("n_ocup", lambda s: 100 * (s == 0).mean()),
        conf_media=("conf_media", "mean"))
    resumen["desde"] = resumen["desde"].dt.date
    resumen["hasta"] = resumen["hasta"].dt.date
    print("\n== Resumen por vista ==")
    print(resumen.round(3).to_string())
    print("\n== Columnas constantes por vista (no aportan al clustering en esa vista) ==")
    cols = CONJUNTOS["C_con_hora_y_dia"]
    for v, g in f.groupby("vista"):
        constantes = [c for c in cols if g[c].nunique() <= 1]
        print(f"{v}: {len(constantes)} de {len(cols)}" + (f" -> {constantes}" if constantes else ""))

    salida = carpeta_fase(cfg, 4)
    resumen.to_csv(salida / "resumen.csv")
    figura_histogramas(f, salida / "ocupacion_rel.png")
    figura_por_hora(f, salida / "ocupacion_por_hora.png")
    figura_rejilla(f, salida / "rejilla_media.png")
    print(f"\nTabla y figuras en {salida}. Para verlas: uv run python -m ocupacion_estacionamientos.visor 4")


if __name__ == "__main__":
    main(*sys.argv[1:])
