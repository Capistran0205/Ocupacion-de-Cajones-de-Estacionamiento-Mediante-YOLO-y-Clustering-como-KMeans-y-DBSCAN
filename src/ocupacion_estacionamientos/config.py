"""Carga de la configuración con rutas resueltas desde la raíz del proyecto,
para que los scripts funcionen sin importar el directorio desde el que se ejecuten."""
from pathlib import Path

import pandas as pd
import yaml

# src/ocupacion_estacionamientos/config.py -> raíz del proyecto
RAIZ = Path(__file__).resolve().parents[2]
CLAVES_RUTA = ("dataset", "indice", "muestra", "espacios", "detecciones", "espacios_pred", "features",
               "clusters", "resultados")


def ruta(p) -> Path:
    """Las rutas relativas se interpretan desde la raíz del proyecto, no desde el directorio actual."""
    p = Path(p)
    return p if p.is_absolute() else RAIZ / p


def cargar_muestra(cfg: dict) -> pd.DataFrame:
    """Muestra de la fase 2 sin las cámaras de `excluir_camaras` (fases 3 a 5)."""
    m = pd.read_parquet(cfg["muestra"])
    fuera = m["camara"].isin(cfg.get("excluir_camaras") or [])
    if fuera.any():
        print(f"Se excluyen {fuera.sum()} imágenes de {sorted(m.loc[fuera, 'camara'].unique())} "
              "(excluir_camaras en el config).")
    return m[~fuera].reset_index(drop=True)


def carpeta_fase(cfg: dict, n: int) -> Path:
    """`resultados/faseN/`: figuras (.png) y tablas (.csv) de la fase N. El visor las muestra solas."""
    p = cfg["resultados"] / f"fase{n}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cargar_config(archivo="configs/default.yaml") -> dict:
    """Acepta una ruta relativa al directorio actual o a la raíz del proyecto."""
    p = Path(archivo)
    if not p.exists():
        p = ruta(archivo)
    if not p.exists():
        raise FileNotFoundError(f"No encuentro la configuración '{archivo}' (buscada también en {RAIZ}).")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k in CLAVES_RUTA:
        if k in cfg:
            cfg[k] = ruta(cfg[k])
    return cfg
