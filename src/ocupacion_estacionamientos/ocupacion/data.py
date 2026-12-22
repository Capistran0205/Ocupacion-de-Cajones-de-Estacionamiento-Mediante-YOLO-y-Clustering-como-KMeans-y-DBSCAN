"""Fase 2: índice, deduplicación, asignación de cámara y muestra.

Uso (desde cualquier carpeta; las rutas se resuelven desde la raíz del proyecto):
    uv run python -m ocupacion_estacionamientos.ocupacion.data [configs/default.yaml]
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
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


# Paleta de referencia (skill dataviz): serie 1 = imagen anotada, serie 2 = imagen descartada
ANOTADA, DESCARTADA = "#2a78d6", "#eb6834"
TINTA, TENUE, GRID, EJE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
EJEMPLOS_DESCARTADAS = ("2012-12-28_08_20_03", "2012-12-28_12_00_08", "2012-12-28_12_30_08")


def _corto(archivo: str) -> str:
    """`2012-12-28_08_20_03_jpg.rf.57708a28….jpg` -> `2012-12-28_08_20_03…rf.57708`."""
    return f"{archivo[:19]}…rf.{archivo.split('.rf.')[-1][:5]}"


def figura_descartadas(df: pd.DataFrame, espacios: pd.DataFrame, salida,
                       ejemplos=EJEMPLOS_DESCARTADAS, semilla: int = 42) -> None:
    """Imágenes sin cajones anotados (se excluyen de la muestra):
    (a) imágenes por día de la cámara afectada; (b) descartadas por split;
    (c) ejemplos descartados entre la última imagen anotada antes y la primera después."""
    sin = df[df["n_total_gt"] == 0]
    if sin.empty:
        return
    cam = sin["camara"].mode()[0]
    c = df[df["camara"] == cam]

    fig = Figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.8, 1.1], hspace=0.55, wspace=0.08, top=0.9, bottom=0.04)
    arriba = gs[0, :].subgridspec(1, 2, width_ratios=[4, 1], wspace=0.15)

    # (a) Línea de tiempo diaria
    ax = fig.add_subplot(arriba[0])
    dias = pd.date_range(c["ts"].min().normalize(), c["ts"].max().normalize(), freq="D")
    cont = (pd.crosstab(c["ts"].dt.normalize(), c["n_total_gt"] == 0)
            .reindex(index=dias, columns=[False, True], fill_value=0))
    ax.bar(dias, cont[False], width=0.8, color=ANOTADA, label="Con cajones anotados")
    ax.bar(dias, cont[True], width=0.8, bottom=cont[False], color=DESCARTADA, label="0 cajones anotados (descartada)")
    d_sin = cont.index[cont[True] > 0]
    tope = cont.sum(axis=1).max()
    ax.annotate(f"{len(sin)} imágenes sin cajones\n{d_sin.min():%d}–{d_sin.max():%d}/{d_sin.max():%m/%Y}",
                (d_sin.max(), cont.loc[d_sin.max(), True]), xytext=(18, 10),
                textcoords="offset points", ha="left", va="bottom", fontsize=9, color=TINTA,
                arrowprops={"arrowstyle": "-", "color": TENUE, "linewidth": 0.8})
    # Primer tramo de días sin ninguna imagen después de las descartadas
    total = cont.sum(axis=1)
    siguiente = total[(total.index > d_sin.max()) & (total > 0)].index
    hueco = total[(total.index > d_sin.max()) & (total.index < (siguiente.min() if len(siguiente) else total.index.max()))]
    if len(hueco) > 2:
        ax.text(hueco.index.min() + (hueco.index.max() - hueco.index.min()) / 2, tope * 0.3,
                f"{len(hueco)} días sin imágenes\nen el dataset", ha="center", va="center", fontsize=8, color=TENUE)
    ax.set_ylim(0, tope * 1.25)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    ax.set_ylabel("Imágenes por día", fontsize=8, color=TENUE)
    ax.set_title(f"(a) Imágenes por día de {cam} (dataset completo)", fontsize=10, color=TINTA, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TENUE, loc="upper right", ncol=2)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
    ax.tick_params(colors=TENUE, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)

    # (b) Descartadas por split
    ax = fig.add_subplot(arriba[1])
    s = sin["split"].value_counts().reindex(["train", "valid", "test"], fill_value=0)
    ax.barh(range(len(s))[::-1], s.to_numpy(), height=0.6, color=DESCARTADA)
    for y, v in zip(range(len(s))[::-1], s.to_numpy()):
        ax.text(v, y, f" {v} ({100 * v / len(sin):.0f} %)", va="center", fontsize=8, color=TINTA)
    ax.set_yticks(range(len(s))[::-1], s.index)
    ax.set_xlim(0, s.max() * 1.55)
    ax.set_title("(b) Descartadas por split", fontsize=10, color=TINTA, loc="left")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
    ax.tick_params(colors=TENUE, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)

    # (c) Ejemplos entre dos referencias anotadas
    anotadas = c[c["n_total_gt"] > 0].sort_values("ts")
    antes = anotadas[anotadas["ts"] < sin["ts"].min()].iloc[-1]
    despues = anotadas[anotadas["ts"] > sin["ts"].max()].iloc[0]
    elegidas = [sin[sin["archivo"].str.startswith(p)].iloc[0] for p in ejemplos
                if sin["archivo"].str.startswith(p).any()]
    if len(elegidas) < 3:
        elegidas = [r for _, r in sin.sample(3, random_state=semilla).sort_values("ts").iterrows()]
    paneles = [(antes, True), *[(r, False) for r in elegidas[:3]], (despues, True)]
    for j, (r, ref) in enumerate(paneles):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(Image.open(ruta(r["ruta"])))
        color = ANOTADA if ref else DESCARTADA
        if ref:
            for _, e in espacios[espacios["archivo"] == r["archivo"]].iterrows():
                ax.add_patch(Rectangle((e["x1"], e["y1"]), e["x2"] - e["x1"], e["y2"] - e["y1"],
                                       fill=False, edgecolor=ANOTADA, linewidth=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        for lado in ax.spines.values():
            lado.set_color(color)
            lado.set_linewidth(3)
        etiqueta = "Referencia anotada" if ref else "Descartada"
        ax.set_title(f"{etiqueta} · {r['split']}\n{r['ts']:%Y-%m-%d %H:%M:%S}\n{_corto(r['archivo'])}",
                     fontsize=8, color=TINTA)
        ax.text(0.5, -0.04, f"{int(r['n_total_gt'])} cajones anotados", transform=ax.transAxes,
                ha="center", va="top", fontsize=9, color=TINTA, weight="bold")
        if j == 0:
            ax.text(0, 1.32, "(c) Ejemplos descartados entre la última imagen anotada anterior y la primera "
                    "posterior (cajas azules = cajones anotados)", transform=ax.transAxes,
                    fontsize=10, color=TINTA, va="bottom")

    fig.suptitle("Imágenes descartadas: fotografías sin cajones anotados en el COCO del dataset",
                 fontsize=12, color=TINTA)
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=100, bbox_inches="tight")


# Cámaras en orden cronológico, con el orden fijo de la paleta categórica
COLOR_CAMARA = {"cam_100": "#2a78d6", "cam_28": "#eb6834", "cam_40": "#1baf7a"}
OCUPADO_GT, VACIO_GT = "#e34948", "#fcfcfb"


def _estilo_ejes(ax, grid="y") -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
    ax.tick_params(colors=TENUE, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figura_validas(df: pd.DataFrame, espacios: pd.DataFrame, salida, semilla: int = 42) -> None:
    """Imágenes válidas (con cajones anotados): (a) imágenes por día y cámara en todo el dataset,
    con las descartadas como contraste; (b) un ejemplo por vista con sus cajones anotados;
    (c) tabla resumen por vista."""
    from ocupacion_estacionamientos.estacionamiento.caracteristicas import asignar_vista

    val = asignar_vista(df[df["n_total_gt"] > 0], espacios)
    sin = df[df["n_total_gt"] == 0]
    vistas = (val.groupby("vista")["ts"].min().sort_values().index.tolist())

    fig = Figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(3, len(vistas), height_ratios=[0.75, 1.15, 0.42], hspace=0.38, wspace=0.08,
                          top=0.93, bottom=0.02)

    # (a) Línea de tiempo
    ax = fig.add_subplot(gs[0, :])
    dia = df["ts"].dt.normalize()
    dias = pd.date_range(dia.min(), dia.max(), freq="D")
    for cam, color in COLOR_CAMARA.items():
        n = val.loc[val["camara"] == cam, "ts"].dt.normalize().value_counts().reindex(dias, fill_value=0)
        ax.bar(dias, n, width=0.85, color=color, label=f"{cam} ({(val['camara'] == cam).sum():,} válidas)".replace(",", " "))
    n_sin = sin["ts"].dt.normalize().value_counts().reindex(dias, fill_value=0)
    ax.bar(dias, n_sin, width=0.85, facecolor="none", edgecolor=TENUE, hatch="////", linewidth=0.6,
           label=f"Descartadas, 0 cajones ({len(sin)})")
    tope = val["ts"].dt.normalize().value_counts().max()
    for v in vistas:
        g = val[val["vista"] == v]
        medio = g["ts"].min() + (g["ts"].max() - g["ts"].min()) / 2
        ax.text(medio, tope * 1.08, f"{v}\n{len(g):,} imágenes".replace(",", " "), ha="center", va="bottom",
                fontsize=9, color=TINTA)
    ax.set_ylim(0, tope * 1.45)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.set_ylabel("Imágenes por día", fontsize=8, color=TENUE)
    ax.set_title(f"(a) Imágenes válidas por día y cámara: {len(val):,} de {len(df):,}".replace(",", " "),
                 fontsize=10, color=TINTA, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TENUE, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=4)
    _estilo_ejes(ax)

    # (b) Un ejemplo por vista
    for j, v in enumerate(vistas):
        g = val[val["vista"] == v]
        candidatas = g[g["ocup_gt"].between(0.35, 0.65)]
        r = (candidatas if len(candidatas) else g).sample(1, random_state=semilla).iloc[0]
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(Image.open(ruta(r["ruta"])))
        for _, e in espacios[espacios["archivo"] == r["archivo"]].iterrows():
            oc = bool(e["ocupado_gt"])
            ax.add_patch(Rectangle((e["x1"], e["y1"]), e["x2"] - e["x1"], e["y2"] - e["y1"], fill=False,
                                   edgecolor=OCUPADO_GT if oc else VACIO_GT, linewidth=1.2 if oc else 0.6))
        ax.set_xticks([])
        ax.set_yticks([])
        for lado in ax.spines.values():
            lado.set_color(COLOR_CAMARA[r["camara"]])
            lado.set_linewidth(3)
        ax.set_title(f"{v} · {r['split']}\n{r['ts']:%Y-%m-%d %H:%M:%S}\n{_corto(r['archivo'])}",
                     fontsize=8, color=TINTA)
        ax.text(0.5, -0.03, f"{int(r['n_total_gt'])} cajones · {int(r['n_ocup_gt'])} ocupados",
                transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TINTA, weight="bold")
        if j == 0:
            ax.text(0, 1.3, "(b) Un ejemplo por vista con sus cajones anotados en el COCO del dataset",
                    transform=ax.transAxes, fontsize=10, color=TINTA, va="bottom")
        if j == len(vistas) - 1:
            ax.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, edgecolor=OCUPADO_GT, linewidth=1.2,
                                         label="Cajón ocupado (anotado)"),
                               Rectangle((0, 0), 1, 1, fill=False, edgecolor=TENUE, linewidth=0.6,
                                         label="Cajón vacío (anotado)")],
                      loc="upper right", bbox_to_anchor=(1, -0.1), ncol=2, frameon=False, fontsize=8,
                      labelcolor=TENUE)

    # (c) Tabla resumen por vista
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    filas = []
    for v in vistas + ["Total"]:
        g = val if v == "Total" else val[val["vista"] == v]
        s = g["split"].value_counts()
        cajones = "—" if v == "Total" else f"{int(g['n_total_gt'].iloc[0])}"
        filas.append([v, cajones, f"{len(g):,}".replace(",", " "),
                      " / ".join(f"{s.get(k, 0):,}".replace(",", " ") for k in ("train", "valid", "test")),
                      f"{g['ts'].min():%d/%m/%Y} – {g['ts'].max():%d/%m/%Y}",
                      f"{g['ts'].dt.date.nunique()}",
                      f"{g['ts'].dt.hour.min()} – {g['ts'].dt.hour.max()} h",
                      f"{g['n_total_gt'].sum():,}".replace(",", " "),
                      f"{g['ocup_gt'].mean():.2f}"])
    tabla = ax.table(cellText=filas, cellLoc="center", bbox=[0, 0, 1, 1],
                     colWidths=[0.09, 0.08, 0.08, 0.17, 0.2, 0.08, 0.08, 0.1, 0.09],
                     colLabels=["Vista", "Cajones\npor imagen", "Imágenes\nválidas", "train / valid / test",
                                "Periodo", "Días con\nimágenes", "Horario", "Cajones\nanotados",
                                "Ocupación\nreal media"])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    for (i, _), celda in tabla.get_celld().items():
        celda.set_edgecolor(GRID)
        if i == 0:
            celda.set_text_props(weight="bold", color=TINTA)
        elif i == len(filas):
            celda.set_text_props(weight="bold", color=TINTA)
        else:
            celda.set_text_props(color=TINTA)
    ax.set_title("(c) Resumen por vista (cam_28 cambió de encuadre: v1 y v2 tienen cajones distintos)",
                 fontsize=10, color=TINTA, loc="left")

    fig.suptitle("Imágenes válidas: fotografías con cajones anotados en el COCO del dataset",
                 fontsize=12, color=TINTA)
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=100, bbox_inches="tight")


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
    figura_descartadas(df, espacios, figura.with_name("imagenes_descartadas.png"), semilla=cfg["semilla"])
    figura_validas(df, espacios, figura.with_name("imagenes_validas.png"), semilla=cfg["semilla"])
    print(f"\nFigura de control: {figura}")
    print("Para verla: uv run python -m ocupacion_estacionamientos.visor 2")


if __name__ == "__main__":
    main(*sys.argv[1:])