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
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from ocupacion_estacionamientos.config import carpeta_fase, cargar_config, cargar_muestra, ruta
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
# Bloques del vector (orden fijo de la paleta categórica): ocupación, espacial, temporal
BLOQUES = [("Ocupación general", COLS_OCUP, "#2a78d6"),
           ("Distribución espacial: rejilla 4×4", COLS_ESPACIAL, "#eb6834"),
           ("Temporal cíclica", COLS_HORA + COLS_DIA, "#1baf7a")]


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


def _panel_vector(ax, ej: pd.Series, constantes: list) -> None:
    """Fila de 24 celdas con el valor de la imagen de ejemplo, agrupadas por bloque y por conjunto."""
    cols = CONJUNTOS["C_con_hora_y_dia"]
    for nombre, grupo, color in BLOQUES:
        i0, i1 = cols.index(grupo[0]), cols.index(grupo[-1]) + 1
        ax.plot([i0 + 0.04, i1 - 0.04], [1.18, 1.18], color=color, linewidth=4, solid_capstyle="round")
        ax.text((i0 + i1) / 2, 1.32, f"{nombre} ({len(grupo)})", ha="center", va="bottom",
                fontsize=10, color=TINTA, weight="bold")
        for i in range(i0, i1):
            c = cols[i]
            fuera = c in constantes
            ax.add_patch(Rectangle((i + 0.04, 0), 0.92, 1, facecolor=to_rgba(color, 0.08 if fuera else 0.22),
                                   edgecolor=color, linewidth=1.2, hatch="////" if fuera else None))
            v = ej[c]
            ax.text(i + 0.5, 0.5, f"{v:.0f}" if c == "n_ocup" else f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color=TENUE if fuera else TINTA)
            ax.text(i + 0.5, -0.08, c, ha="center", va="top", rotation=90, fontsize=8, color=TENUE)
    for j, (nombre, cc) in enumerate(CONJUNTOS.items()):
        y = -1.15 - 0.42 * j
        ax.plot([0.04, len(cc) - 0.04], [y, y], color=TENUE, linewidth=1.5)
        for x in (0.04, len(cc) - 0.04):
            ax.plot([x, x], [y, y + 0.14], color=TENUE, linewidth=1.5)
        ax.text(len(cc) + 0.15, y, f"Conjunto {nombre} — {len(cc)} variables", va="center",
                fontsize=9, color=TINTA)
    ax.text(0, 1.72, f"(a) Vector de una imagen de ejemplo ({ej['vista']}, {ej['ts']:%Y-%m-%d %H:%M}). "
            "Celdas rayadas: constantes en esta vista, se eliminan antes de escalar.",
            fontsize=9, color=TENUE, va="bottom")
    ax.set_xlim(-0.1, len(cols) + 6.5)
    ax.set_ylim(-2.25, 1.85)
    ax.axis("off")


def figura_estructura(f: pd.DataFrame, det: pd.DataFrame, espacios: pd.DataFrame, salida,
                      vista: str = "cam_40", semilla: int = 42, ancho: int = 640, alto: int = 640) -> None:
    """Estructura del vector de características (para documentarlo en el artículo):
    (a) las 24 variables por bloque y por conjunto, con los valores de una imagen de ejemplo;
    (b) la imagen con la rejilla 4×4 y los espacios ocupados; (c) la rejilla resultante;
    (d) la codificación cíclica de la hora."""
    g = f[(f["vista"] == vista) & f["ocup_rel"].between(0.4, 0.7)]
    ej = g.sample(1, random_state=semilla).iloc[0]
    constantes = [c for c in CONJUNTOS["C_con_hora_y_dia"] if f.loc[f["vista"] == vista, c].nunique() <= 1]
    esp = espacios[espacios["archivo"] == ej["archivo"]]
    d = emparejar(det[det["ruta"] == ej["ruta"]], esp).dropna(subset=["espacio"])
    ocupados = set(d["espacio"].astype(int))
    color_esp = BLOQUES[1][2]
    color_t = BLOQUES[2][2]

    fig = Figure(figsize=(15, 9.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.85, 1.25], hspace=-0.08, wspace=0.28,
                          top=0.97, bottom=0.05)
    _panel_vector(fig.add_subplot(gs[0, :]), ej, constantes)

    # (b) Imagen con la rejilla y los espacios
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(Image.open(ruta(ej["ruta"])))
    for _, e in esp.iterrows():
        oc = e["espacio"] in ocupados
        ax.add_patch(Rectangle((e["x1"], e["y1"]), e["x2"] - e["x1"], e["y2"] - e["y1"], fill=False,
                               edgecolor=color_esp if oc else "#fcfcfb", linewidth=1.6 if oc else 0.7))
        if oc:
            ax.plot((e["x1"] + e["x2"]) / 2, (e["y1"] + e["y2"]) / 2, "o", color=color_esp, markersize=4,
                    markeredgecolor="#fcfcfb", markeredgewidth=0.8)
    for k in range(1, REJILLA[0]):
        ax.axvline(k * ancho / REJILLA[0], color="#fcfcfb", linewidth=1.2, linestyle="--")
    for k in range(1, REJILLA[1]):
        ax.axhline(k * alto / REJILLA[1], color="#fcfcfb", linewidth=1.2, linestyle="--")
    for i in range(REJILLA[0] * REJILLA[1]):
        fila, col = divmod(i, REJILLA[0])
        ax.text(col * ancho / REJILLA[0] + 6, fila * alto / REJILLA[1] + 6, f"c{i}", fontsize=7, va="top",
                color=TINTA, bbox={"boxstyle": "round,pad=0.15", "facecolor": "#fcfcfb", "edgecolor": "none",
                                    "alpha": 0.85})
    ax.set_xlim(0, ancho)
    ax.set_ylim(alto, 0)
    ax.axis("off")
    ax.legend(handles=[Patch(facecolor="none", edgecolor=color_esp, linewidth=1.6, label="Cajón ocupado (predicho)"),
                       Patch(facecolor="none", edgecolor=TENUE, linewidth=0.7, label="Cajón vacío")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=8, labelcolor=TENUE)
    ax.set_title(f"(b) Imagen 640×640 dividida en 4×4\n{int(ej['n_ocup'])} de {int(ej['n_espacios'])} cajones "
                 f"ocupados (ocup_rel = {ej['ocup_rel']:.2f})", fontsize=9, color=TINTA)

    # (c) Rejilla resultante
    ax = fig.add_subplot(gs[1, 1])
    m = ej[COLS_ESPACIAL].to_numpy(dtype=float).reshape(REJILLA[1], REJILLA[0])
    ax.imshow(m, cmap=SECUENCIAL, vmin=0, vmax=max(m.max(), 1e-9))
    for (i, j), val in np.ndenumerate(m):
        c = f"c{i * REJILLA[0] + j}"
        ax.text(j, i - 0.18, c, ha="center", va="center", fontsize=7,
                color="#ffffff" if val > 0.6 * m.max() else TENUE)
        ax.text(j, i + 0.12, f"{val:.2f}", ha="center", va="center", fontsize=9,
                color="#ffffff" if val > 0.6 * m.max() else TINTA, weight="bold" if val > 0 else None)
        if c in constantes:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor=EJE, linewidth=0))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(c) Fracción de los cajones ocupados en cada celda\n(suma 1; todo 0 si no hay ocupados)",
                 fontsize=9, color=TINTA)

    # (d) Codificación cíclica de la hora
    ax = fig.add_subplot(gs[1, 2])
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.sin(t), np.cos(t), color=EJE, linewidth=1)
    horas_con_datos = set(f["ts"].dt.hour)
    for h in range(24):
        x, y = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
        lleno = h in horas_con_datos
        ax.plot(x, y, "o", markersize=8, color=color_t if lleno else "#fcfcfb",
                markeredgecolor=color_t, markeredgewidth=1.2)
        ax.text(1.17 * x, 1.17 * y, f"{h}", ha="center", va="center", fontsize=7, color=TENUE)
    ax.plot(ej["hora_sin"], ej["hora_cos"], "*", markersize=16, color=TINTA)
    ax.annotate(f"ejemplo {ej['ts']:%H:%M}\n({ej['hora_sin']:.2f}, {ej['hora_cos']:.2f})",
                (ej["hora_sin"], ej["hora_cos"]), xytext=(0, -0.05), textcoords="data", ha="center",
                fontsize=8, color=TINTA, arrowprops={"arrowstyle": "-", "color": TENUE, "linewidth": 0.8})
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.axhline(0, color=GRID, linewidth=0.6, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.6, zorder=0)
    ax.set_xlabel("hora_sin = sin(2π·h/24)", fontsize=8, color=TENUE)
    ax.set_ylabel("hora_cos = cos(2π·h/24)", fontsize=8, color=TENUE)
    _ejes(ax)
    ax.grid(False)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=color_t, label="Hora con imágenes en la muestra"),
                       Line2D([], [], marker="o", linestyle="", color="#fcfcfb", markeredgecolor=color_t,
                              label="Hora sin imágenes")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8, labelcolor=TENUE)
    ax.set_title("(d) Hora en el círculo unitario: 23 h queda junto a 0 h\n"
                 "(el día usa lo mismo con periodo 7: dia_sin, dia_cos)", fontsize=9, color=TINTA)

    fig.suptitle("Estructura del vector de características por imagen (Fase 4)", fontsize=12, color=TINTA, y=0.995)
    fig.savefig(salida, dpi=110, bbox_inches="tight")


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
    det = cargar_detecciones(cfg["detecciones"])
    f = construir_features(muestra, det, espacios)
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
    figura_estructura(f, det, espacios, salida / "estructura_vector.png", semilla=cfg["semilla"])
    print(f"\nTabla y figuras en {salida}. Para verlas: uv run python -m ocupacion_estacionamientos.visor 4")


if __name__ == "__main__":
    main(*sys.argv[1:])
