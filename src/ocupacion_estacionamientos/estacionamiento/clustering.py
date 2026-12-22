"""Fase 5: K-Means vs. DBSCAN por vista y por conjunto de características.

Uso (después de la fase 4):
    uv run python -m ocupacion_estacionamientos.estacionamiento.clustering [configs/default.yaml]

Diseño:
- Se agrupa dentro de cada vista (cámara y encuadre); nunca se mezclan vistas.
- Mismos datos, mismo escalado y misma semilla para los dos algoritmos. Antes de escalar se quitan
  las columnas constantes de la vista (celdas de la rejilla sin espacios).
- K-Means: barrido de k. DBSCAN: min_samples × eps tomado de percentiles de la k-distancia.
  Además, K-Means con el mismo número de clusters que encontró DBSCAN (comparación justa).
- Todo se repite sobre PCA (`pca_varianza` de la varianza), porque DBSCAN sufre con muchas dimensiones.
- La "mejor" configuración de cada algoritmo se elige por silhouette (métrica interna), nunca por las
  externas; en DBSCAN además con ruido <= `max_ruido_pct`. Se reporta cuántas configuraciones probó cada uno.
- Referencias externas, independientes de YOLO: nivel de ocupación real (tercios fijos de `ocup_gt`) y
  franja horaria. La franja es circular para los conjuntos B y C, que contienen la hora.
"""
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ocupacion_estacionamientos.config import cargar_config, carpeta_fase
from ocupacion_estacionamientos.estacionamiento.caracteristicas import CONJUNTOS

GRUPO = ["vista", "conjunto", "espacio", "algoritmo"]

# Paleta de referencia (skill dataviz)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
RUIDO = "#E230C2"
TINTA, TENUE, GRID, EJE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def preparar(g: pd.DataFrame, cols: list, pca: float | None = None, semilla: int = 42) -> np.ndarray:
    """Columnas del conjunto sin las constantes de la vista, escaladas y, si se pide, en PCA."""
    X = g[cols]
    X = StandardScaler().fit_transform(X.loc[:, X.std() > 0].to_numpy())
    if pca:
        X = PCA(n_components=pca, svd_solver="full", random_state=semilla).fit_transform(X)
    return X


def kdistancias(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Distancia de núcleo de DBSCAN (al vecino número `min_samples`, contando el propio punto), ordenada."""
    d, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(d[:, -1])


def medir(fn, repeticiones: int = 3):
    """(resultado, tiempo mediano en ms, pico de memoria en MB). El tiempo se mide sin tracemalloc,
    que lo infla; la memoria, en una corrida aparte."""
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        res = fn()
        tiempos.append(time.perf_counter() - t0)
    tracemalloc.start()
    fn()
    pico = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return res, 1000 * float(np.median(tiempos)), pico


def ajustar_kmeans(X, k, semilla=42):
    return KMeans(n_clusters=k, n_init=10, random_state=semilla).fit_predict(X)


def ajustar_dbscan(X, eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def referencias(g: pd.DataFrame) -> dict:
    """Particiones reales para ARI y NMI, independientes de YOLO."""
    return {
        "ocupacion": pd.cut(g["ocup_gt"], [0, 1 / 3, 2 / 3, 1], include_lowest=True, labels=False).to_numpy(),
        "franja": pd.cut(g["ts"].dt.hour, [0, 10, 14, 24], right=False, labels=False).to_numpy(),
    }


def metricas(X, etiquetas, referencias=None) -> dict:
    """Internas sin los puntos de ruido; externas sobre todos los puntos (el ruido cuenta como un grupo).
    `silhouette_todos` incluye el ruido como un grupo más: quitarlo favorece a DBSCAN, que deja fuera
    justo los puntos difíciles, así que esta es la silhouette comparable entre algoritmos."""
    etiquetas = np.asarray(etiquetas)
    ok = etiquetas != -1
    n_clusters = len(set(etiquetas[ok]))
    out = {"n_clusters": n_clusters, "pct_ruido": 100 * (~ok).mean()}
    if n_clusters >= 2 and ok.sum() > n_clusters:
        out["silhouette"] = silhouette_score(X[ok], etiquetas[ok])
        out["silhouette_todos"] = silhouette_score(X, etiquetas) if (~ok).any() else out["silhouette"]
        out["davies_bouldin"] = davies_bouldin_score(X[ok], etiquetas[ok])
        out["calinski_harabasz"] = calinski_harabasz_score(X[ok], etiquetas[ok])
    for nombre, ref in (referencias or {}).items():
        out[f"ARI_{nombre}"] = adjusted_rand_score(ref, etiquetas)
        out[f"NMI_{nombre}"] = normalized_mutual_info_score(ref, etiquetas)
    return out


def correr(f: pd.DataFrame, cc: dict, semilla: int) -> tuple[pd.DataFrame, list]:
    """Todas las configuraciones. Devuelve (una fila por corrida, etiquetas de cada corrida)."""
    filas, etiquetas = [], []
    k_min, k_max = cc["kmeans_k"]
    espacios = {"original": None, f"pca{round(100 * cc['pca_varianza'])}": cc["pca_varianza"]}
    for vista, g in f.groupby("vista"):
        g = g.reset_index(drop=True)
        ref = referencias(g)
        for conjunto, cols in CONJUNTOS.items():
            for espacio, pca in espacios.items():
                X = preparar(g, cols, pca, semilla)
                base = {"vista": vista, "conjunto": conjunto, "espacio": espacio, "dims": X.shape[1]}

                def agregar(algoritmo, param, etq, t, mem):
                    filas.append({**base, "algoritmo": algoritmo, "param": param, "tiempo_ms": t,
                                  "mem_mb": mem, **metricas(X, etq, ref)})
                    etiquetas.append(etq)

                for k in range(k_min, k_max + 1):
                    agregar("kmeans", f"k={k}", *medir(lambda: ajustar_kmeans(X, k, semilla), cc["repeticiones"]))
                k_dbscan = set()
                for ms in cc["dbscan_min_samples"]:
                    kd = kdistancias(X, ms)
                    for eps in sorted({round(float(np.percentile(kd, p)), 4) for p in cc["dbscan_percentiles"]}):
                        agregar("dbscan", f"eps={eps:.3f},ms={ms}",
                                *medir(lambda: ajustar_dbscan(X, eps, ms), cc["repeticiones"]))
                        k_dbscan.add(filas[-1]["n_clusters"])
                for k in sorted(k for k in k_dbscan if k >= 2 and not k_min <= k <= k_max):
                    agregar("kmeans", f"k={k}", *medir(lambda: ajustar_kmeans(X, k, semilla), cc["repeticiones"]))
    return pd.DataFrame(filas), etiquetas


def seleccionar(df: pd.DataFrame, max_ruido: float) -> pd.DataFrame:
    """Mejor configuración por silhouette en cada vista × conjunto × espacio × algoritmo, más
    K-Means con el k que encontró el DBSCAN elegido. `configs_probadas` cuenta todas las corridas."""
    validas = df[(df["n_clusters"] >= 2) & df["silhouette"].notna()
                 & ((df["algoritmo"] == "kmeans") | (df["pct_ruido"] <= max_ruido))]
    elegidas = df.loc[validas.groupby(GRUPO)["silhouette"].idxmax()]
    pares = []
    for _, r in elegidas[elegidas["algoritmo"] == "dbscan"].iterrows():
        m = df[(df[GRUPO[:3]] == r[GRUPO[:3]]).all(axis=1) & (df["algoritmo"] == "kmeans")
               & (df["param"] == f"k={r['n_clusters']}")]
        pares.append(m.assign(algoritmo="kmeans_k_dbscan"))
    sel = pd.concat([elegidas, *pares]).sort_values(GRUPO)
    probadas = df.groupby(GRUPO).size().rename("configs_probadas")
    sel = sel.join(probadas, on=GRUPO)
    sel.loc[sel["algoritmo"] == "kmeans_k_dbscan", "configs_probadas"] = 1
    return sel


def _ejes(ax, grid="y") -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
    ax.tick_params(colors=TENUE, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figura_barrido_kmeans(df: pd.DataFrame, salida) -> None:
    """Silhouette y Davies-Bouldin contra k, por vista y conjunto (espacio original)."""
    km = df[(df["algoritmo"] == "kmeans") & (df["espacio"] == "original")].copy()
    km["k"] = km["param"].str.removeprefix("k=").astype(int)
    vistas = sorted(km["vista"].unique())
    fig = Figure(figsize=(4.2 * len(vistas), 6.4))
    ejes = fig.subplots(2, len(vistas), squeeze=False)
    for j, v in enumerate(vistas):
        for i, (met, nombre) in enumerate([("silhouette", "Silhouette (más alto, mejor)"),
                                           ("davies_bouldin", "Davies-Bouldin (más bajo, mejor)")]):
            ax = ejes[i, j]
            for color, conjunto in zip(SERIES, CONJUNTOS):
                g = km[(km["vista"] == v) & (km["conjunto"] == conjunto)].sort_values("k")
                g = g[g["k"] <= 10]
                ax.plot(g["k"], g[met], color=color, linewidth=2, marker="o", markersize=4,
                        label=conjunto.split("_", 1)[0])
            ax.set_title(v if i == 0 else "", fontsize=10, color=TINTA)
            ax.set_xlabel("k" if i == 1 else "", fontsize=8, color=TENUE)
            if j == 0:
                ax.set_ylabel(nombre, fontsize=8, color=TENUE)
            _ejes(ax)
    ejes[0, 0].legend(title="Conjunto", frameon=False, fontsize=8, title_fontsize=8, labelcolor=TENUE)
    fig.suptitle("K-Means: barrido de k (espacio original)", fontsize=11, color=TINTA)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def figura_kdistancias(f: pd.DataFrame, cc: dict, semilla: int, salida, conjunto="B_con_hora") -> None:
    """Curvas de k-distancia con los eps probados (percentiles), por vista."""
    vistas = sorted(f["vista"].unique())
    fig = Figure(figsize=(4.2 * len(vistas), 3.8))
    ejes = fig.subplots(1, len(vistas), squeeze=False)[0]
    for ax, v in zip(ejes, vistas):
        X = preparar(f[f["vista"] == v], CONJUNTOS[conjunto], None, semilla)
        for color, ms in zip(SERIES, cc["dbscan_min_samples"]):
            kd = kdistancias(X, ms)
            ax.plot(np.arange(len(kd)), kd, color=color, linewidth=2, label=f"min_samples={ms}")
            for p in cc["dbscan_percentiles"]:
                x = p / 100 * (len(kd) - 1)
                ax.plot(x, np.percentile(kd, p), "o", color=color, markersize=5,
                        markeredgecolor="#fcfcfb", markeredgewidth=1)
        ax.set_title(v, fontsize=10, color=TINTA)
        ax.set_xlabel("Puntos ordenados", fontsize=8, color=TENUE)
        _ejes(ax)
    ejes[0].set_ylabel("Distancia de núcleo", fontsize=8, color=TENUE)
    ejes[0].legend(frameon=False, fontsize=8, labelcolor=TENUE)
    fig.suptitle(f"DBSCAN: k-distancias ({conjunto}, original); los puntos marcan los eps probados "
                 f"(percentiles {', '.join(map(str, cc['dbscan_percentiles']))})", fontsize=10, color=TINTA)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def figura_externas(sel: pd.DataFrame, salida) -> None:
    """ARI de la configuración elegida de cada algoritmo frente a las dos referencias (espacio original)."""
    s = sel[(sel["espacio"] == "original") & sel["algoritmo"].isin(["kmeans", "dbscan"])]
    vistas = sorted(s["vista"].unique())
    conjuntos = list(CONJUNTOS)
    fig = Figure(figsize=(4.2 * len(vistas), 6.4))
    ejes = fig.subplots(2, len(vistas), squeeze=False, sharey=True)
    x = np.arange(len(conjuntos))
    for i, (met, nombre) in enumerate([("ARI_ocupacion", "ARI vs. nivel de ocupación real"),
                                       ("ARI_franja", "ARI vs. franja horaria (B y C contienen la hora)")]):
        for j, v in enumerate(vistas):
            ax = ejes[i, j]
            for desplaz, color, alg in ((-0.2, SERIES[0], "kmeans"), (0.2, SERIES[1], "dbscan")):
                g = s[(s["vista"] == v) & (s["algoritmo"] == alg)].set_index("conjunto").reindex(conjuntos)
                ax.bar(x + desplaz, g[met].fillna(0), width=0.38, color=color,
                       label="K-Means" if alg == "kmeans" else "DBSCAN")
                for xi, val, n in zip(x + desplaz, g[met], g["n_clusters"]):
                    if pd.notna(val):
                        ax.text(xi, max(val, 0), f"{val:.2f}\nk={int(n)}", ha="center", va="bottom",
                                fontsize=7, color=TENUE)
            ax.axhline(0, color=EJE, linewidth=0.8)
            ax.set_xticks(x, [c.split("_", 1)[0] for c in conjuntos])
            ax.set_title(v if i == 0 else "", fontsize=10, color=TINTA)
            if j == 0:
                ax.set_ylabel(nombre, fontsize=8, color=TENUE)
            _ejes(ax)
    ejes[0, 0].set_ylim(min(-0.05, s[["ARI_ocupacion", "ARI_franja"]].min().min() - 0.05), 1.05)
    ejes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TENUE)
    fig.suptitle("Configuración elegida por silhouette: concordancia con las referencias reales",
                 fontsize=11, color=TINTA)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


def figura_pca(f: pd.DataFrame, sel: pd.DataFrame, clusters: pd.DataFrame, semilla: int, salida,
               conjunto="B_con_hora") -> None:
    """Proyección PCA 2D coloreada por cluster: K-Means y DBSCAN elegidos, lado a lado por vista."""
    vistas = sorted(f["vista"].unique())
    fig = Figure(figsize=(4.2 * len(vistas), 8))
    ejes = fig.subplots(2, len(vistas), squeeze=False)
    for j, v in enumerate(vistas):
        g = f[f["vista"] == v].reset_index(drop=True)
        P = PCA(n_components=2, random_state=semilla).fit_transform(preparar(g, CONJUNTOS[conjunto], None, semilla))
        for i, alg in enumerate(["kmeans", "dbscan"]):
            ax = ejes[i, j]
            c = clusters[(clusters["vista"] == v) & (clusters["conjunto"] == conjunto)
                         & (clusters["espacio"] == "original") & (clusters["algoritmo"] == alg)]
            if c.empty:
                ax.set_title(f"{v} · {alg}: sin solución válida", fontsize=9, color=TINTA)
                ax.axis("off")
                continue
            etq = g["archivo"].map(c.set_index("archivo")["cluster"]).to_numpy()
            ruido = etq == -1
            if ruido.any():
                ax.scatter(P[ruido, 0], P[ruido, 1], s=8, color=RUIDO, label="ruido")
            for k in sorted(set(etq[~ruido])):
                m = etq == k
                ax.scatter(P[m, 0], P[m, 1], s=10, color=SERIES[k] if k < len(SERIES) else RUIDO,
                           edgecolors="#fcfcfb", linewidths=0.3, label=f"C{k}" if k < len(SERIES) else None)
            r = sel[(sel["vista"] == v) & (sel["conjunto"] == conjunto) & (sel["espacio"] == "original")
                    & (sel["algoritmo"] == alg)].iloc[0]
            ax.set_title(f"{v} · {'K-Means' if alg == 'kmeans' else 'DBSCAN'} ({r['param']}, "
                         f"ruido {r['pct_ruido']:.0f} %)", fontsize=9, color=TINTA)
            ax.set_xlabel("PC1", fontsize=8, color=TENUE)
            ax.set_ylabel("PC2", fontsize=8, color=TENUE)
            _ejes(ax, grid=None)
            ax.legend(frameon=False, fontsize=7, labelcolor=TENUE, markerscale=1.5, loc="best")
    fig.suptitle(f"Clusters elegidos en la proyección PCA 2D ({conjunto}, espacio original)",
                 fontsize=11, color=TINTA)
    fig.tight_layout()
    fig.savefig(salida, dpi=100)


GANADORA, OTRA = SERIES[0], "#9c9b95"  # cuchilla de la k elegida / del resto de k


def figura_silueta_kmeans(f: pd.DataFrame, df: pd.DataFrame, carpeta, semilla: int = 42,
                          vistas=("cam_28_v1", "cam_40"), k_rango=(2, 10)) -> list:
    """Diagrama de silueta (cuchillas) de K-Means para cada k de `k_rango`, una figura por vista.
    Usa el conjunto de la configuración ganadora de la vista (máxima silhouette en el espacio original).
    Cada barra horizontal es una imagen; dentro de cada cluster se ordenan de mayor a menor coeficiente.
    La línea discontinua es la silhouette media, el criterio con que se eligió k. Devuelve las rutas."""
    km = df[(df["algoritmo"] == "kmeans") & (df["espacio"] == "original")].copy()
    km["k"] = km["param"].str.removeprefix("k=").astype(int)
    km = km[km["k"].between(*k_rango)]
    ks = list(range(k_rango[0], k_rango[1] + 1))
    rutas = []
    for v in vistas:
        mejor = km[km["vista"] == v].loc[lambda d: d["silhouette"].idxmax()]
        conj, k_gana = mejor["conjunto"], int(mejor["k"])
        X = preparar(f[f["vista"] == v].reset_index(drop=True), CONJUNTOS[conj], None, semilla)
        res = {k: (etq := ajustar_kmeans(X, k, semilla), silhouette_samples(X, etq)) for k in ks}
        x_min = min(-0.1, min(s.min() for _, s in res.values()) - 0.05)
        hueco = max(6, round(0.035 * len(X)))

        cols = 3
        filas = -(-len(ks) // cols)
        fig = Figure(figsize=(13, 4.1 * filas))
        ejes = fig.subplots(filas, cols, squeeze=False, sharex=True)
        for ax, k in zip(ejes.flat, ks):
            etq, s = res[k]
            media = s.mean()
            gana = k == k_gana
            color = GANADORA if gana else OTRA
            y = hueco
            for cl in range(k):
                v_cl = np.sort(s[etq == cl])[::-1]
                ax.fill_betweenx(np.arange(y, y + len(v_cl)), 0, v_cl, color=color, linewidth=0)
                ax.text(x_min + 0.02, y + len(v_cl) / 2, f"C{cl} ({len(v_cl)})", va="center",
                        fontsize=6.5, color=TENUE)
                y += len(v_cl) + hueco
            ax.axvline(media, color=TINTA, linestyle="--", linewidth=1.2)
            ax.axvline(0, color=EJE, linewidth=0.8)
            ax.text(media, y, f" media {media:.2f}", va="bottom", ha="left", fontsize=8, color=TINTA)
            ax.set_ylim(0, y + hueco * 2.2)
            ax.set_xlim(x_min, 1)
            ax.set_yticks([])
            ax.set_title(f"k = {k}" + ("  ★ elegida (máxima silhouette)" if gana else ""), fontsize=10,
                         color=TINTA, weight="bold" if gana else "normal", loc="left")
            for lado in ("top", "right", "left"):
                ax.spines[lado].set_visible(False)
            ax.spines["bottom"].set_color(EJE)
            ax.tick_params(colors=TENUE, labelsize=8)
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            if gana:
                ax.set_facecolor("#f1f6fd")
        for ax in ejes.flat[len(ks):]:
            ax.axis("off")
        for ax in ejes[-1]:
            ax.set_xlabel("Coeficiente de silueta", fontsize=9, color=TENUE)
        fig.suptitle(f"Diagrama de silueta de K-Means · {v} · conjunto {conj} · {len(X)} imágenes\n"
                     f"Se probó k = {k_rango[0]}–{k_rango[1]} y se eligió k = {k_gana} por la mayor silhouette "
                     f"media ({mejor['silhouette']:.2f}). Etiqueta: cluster (n.º de imágenes); "
                     "línea discontinua: silhouette media", fontsize=11, color=TINTA)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        ruta = carpeta / f"kmeans_silueta_{v}.png"
        fig.savefig(ruta, dpi=110)
        rutas.append(ruta)
    return rutas


def main(config="configs/default.yaml") -> None:
    cfg = cargar_config(config)
    cc, semilla = cfg["clustering"], cfg["semilla"]
    f = pd.read_parquet(cfg["features"])
    f = f[~f["camara"].isin(cfg.get("excluir_camaras") or [])].reset_index(drop=True)
    print(f"Características: {len(f)} imágenes en {f['vista'].nunique()} vistas "
          f"({f['vista'].value_counts().sort_index().to_dict()})")

    df, etiquetas = correr(f, cc, semilla)
    sel = seleccionar(df, cc["max_ruido_pct"])
    print(f"Corridas: {len(df)} ({df['algoritmo'].value_counts().to_dict()})")

    # Etiquetas por imagen de las configuraciones elegidas (entrada de la fase 6)
    clusters = []
    for i, r in sel.iterrows():
        g = f[f["vista"] == r["vista"]].reset_index(drop=True)
        clusters.append(pd.DataFrame({"archivo": g["archivo"], **{c: r[c] for c in GRUPO},
                                      "param": r["param"], "cluster": etiquetas[i]}))
    clusters = pd.concat(clusters, ignore_index=True)
    cfg["clusters"].parent.mkdir(parents=True, exist_ok=True)
    clusters.to_parquet(cfg["clusters"], index=False)

    salida = carpeta_fase(cfg, 5)
    df.to_csv(cfg["clusters"].with_name("comparativa_clustering.csv"), index=False)
    cols = ["vista", "conjunto", "algoritmo", "param", "n_clusters", "pct_ruido", "silhouette",
            "silhouette_todos", "davies_bouldin", "ARI_ocupacion", "ARI_franja", "tiempo_ms", "configs_probadas"]
    for espacio in sel["espacio"].unique():
        tabla = sel.loc[sel["espacio"] == espacio, cols].copy()
        tabla["conjunto"] = tabla["conjunto"].str.split("_", n=1).str[0]
        nombre = "resumen" if espacio == "original" else f"resumen_{espacio}"
        tabla.to_csv(salida / f"{nombre}.csv", index=False)
        print(f"\n== Configuración elegida por silhouette (espacio {espacio}) ==")
        print(tabla.round(3).to_string(index=False))

    print("\n== Eficiencia media por algoritmo (todas las corridas) ==")
    print(df.groupby("algoritmo")[["tiempo_ms", "mem_mb"]].median().round(2).to_string())

    figura_barrido_kmeans(df, salida / "kmeans_barrido.png")
    figura_kdistancias(f, cc, semilla, salida / "dbscan_kdistancias.png")
    figura_externas(sel, salida / "comparacion_ari.png")
    figura_pca(f, sel, clusters, semilla, salida / "pca_clusters.png")
    figura_silueta_kmeans(f, df, salida, semilla, k_rango=tuple(cc["kmeans_k"]))
    print(f"\nComparativa completa: {cfg['clusters'].with_name('comparativa_clustering.csv')}")
    print(f"Etiquetas elegidas: {cfg['clusters']}")
    print(f"Tablas y figuras en {salida}. Para verlas: uv run python -m ocupacion_estacionamientos.visor 5")


if __name__ == "__main__":
    main(*sys.argv[1:])
