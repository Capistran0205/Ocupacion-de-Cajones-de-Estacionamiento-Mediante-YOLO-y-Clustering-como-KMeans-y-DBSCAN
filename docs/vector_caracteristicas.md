# Vector de características por imagen (Fase 4)

Fuente: [`caracteristicas.py`](../src/ocupacion_estacionamientos/estacionamiento/caracteristicas.py) ·
salida: `data/processed/features.parquet` (947 imágenes) ·
figura: [`resultados/fase4/estructura_vector.png`](../resultados/fase4/estructura_vector.png)

Cada fotografía se resume en **una fila de 24 variables numéricas** organizadas en tres bloques.
Todas se calculan **después del filtro por cajones** de la Fase 3: una detección de YOLO cuenta solo
si su centro cae dentro de la caja de algún cajón anotado. Las detecciones fuera de los cajones se descartan.

```
 ┌──────── Ocupación (4) ────────┐┌────────── Distribución espacial 4×4 (16) ──────────┐┌──── Temporal (4) ────┐
 [n_ocup ocup_rel conf_media area_media][c0 c1 c2 … c15][hora_sin hora_cos dia_sin dia_cos]
 └──────────────────────── Conjunto A (20) ─────────────────────────┘
 └────────────────────────────── Conjunto B (22) ─────────────────────────────┘
 └───────────────────────────────────── Conjunto C (24) ────────────────────────────────────┘
```

---

## 1. Bloque de ocupación general (4 variables)

| Variable | Definición | Cálculo | Rango observado (media) |
|---|---|---|---|
| `n_ocup` | Cajones ocupados | Nº de cajones con al menos una detección asignada. Cada cajón cuenta una sola vez | 0 – 40 (18.3) |
| `ocup_rel` | Ocupación relativa | `n_ocup / n_espacios`, donde `n_espacios` = 28 o 40 según la cámara | 0 – 1 (0.52) |
| `conf_media` | Confianza media de detección | Promedio de la confianza de YOLO de las detecciones asignadas a cajones (0 si no hay) | 0 – 0.84 (0.48) |
| `area_media` | Tamaño medio de las detecciones | Área media de las cajas detectadas asignadas, dividida entre el área de la imagen (640 × 640) | 0 – 0.023 (0.005) |

## 2. Bloque de distribución espacial (16 variables)

La **imagen** (640 × 640 px) se divide en una cuadrícula de 4 × 4. Las celdas se numeran por filas,
de izquierda a derecha y de arriba abajo:

|   | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|
| **fila 1** | c0 | c1 | c2 | c3 |
| **fila 2** | c4 | c5 | c6 | c7 |
| **fila 3** | c8 | c9 | c10 | c11 |
| **fila 4** | c12 | c13 | c14 | c15 |

- **Qué mide cada celda:** la **fracción de los cajones ocupados** cuyo centro cae en esa celda,
  es decir, `cajones ocupados en la celda / n_ocup`.
- **Suma por imagen:** 1 si hay al menos un cajón ocupado y 0 en todas las celdas si no hay ninguno
  (211 de 947 imágenes, el 22 %).
- **Qué no mide:** la cantidad de ocupación, que ya está en `n_ocup` y `ocup_rel`. La rejilla describe
  **dónde** se concentran los ocupados, no **cuántos** son.
- **Celdas sin cajones:** algunas celdas no contienen ningún cajón en una vista, así que valen siempre 0
  y se eliminan antes de agrupar:

| Vista | Celdas constantes (se eliminan) | Celdas útiles |
|---|---|---|
| cam_28_v1 | c0, c3, c7, c8, c9, c11, c12, c15 | 8 |
| cam_28_v2 | c0, c2, c3, c7, c9, c11, c12, c15 | 8 |
| cam_40 | c0, c4, c8, c12, c13, c15 | 10 |

## 3. Bloque temporal con codificación cíclica (4 variables)

| Variable | Fórmula | Periodo |
|---|---|---|
| `hora_sin` | sin(2π · h / 24) | 24 h |
| `hora_cos` | cos(2π · h / 24) | 24 h |
| `dia_sin` | sin(2π · d / 7) | 7 días |
| `dia_cos` | cos(2π · d / 7) | 7 días |

- `h` = hora decimal (`hora + minutos/60`), obtenida del nombre del archivo.
- `d` = día de la semana (0 = lunes … 6 = domingo).
- **Por qué es cíclica:** con la hora como número lineal, 23:00 y 00:00 quedan a 23 unidades de distancia.
  En el círculo unitario quedan juntas. Hacen falta seno y coseno a la vez, porque con uno solo
  dos horas distintas tendrían el mismo valor.
- **Cobertura real:** la muestra tiene imágenes de 6 a 20 h y de los 7 días de la semana.

## 4. Conjuntos de características comparados

| Conjunto | Bloques | Nº de variables | Propósito |
|---|---|---|---|
| **A** `A_ocupacion_espacial` | Ocupación + espacial | 20 | Agrupar solo por el estado del estacionamiento |
| **B** `B_con_hora` | A + hora | 22 | Ver si la hora aporta a los grupos |
| **C** `C_con_hora_y_dia` | B + día | 24 | Exploratorio: hay pocas semanas por cámara |

Dimensiones que llegan realmente al algoritmo después de quitar las columnas constantes de cada vista:

| Vista | A | B | C | A (PCA 95 %) | B (PCA 95 %) | C (PCA 95 %) |
|---|---|---|---|---|---|---|
| cam_28_v1 | 12 | 14 | 16 | 6 | 8 | 9 |
| cam_28_v2 | 12 | 14 | 16 | 7 | 9 | 10 |
| cam_40 | 14 | 16 | 18 | 9 | 11 | 12 |

## 5. Preprocesamiento antes del clustering (Fase 5)

1. Se separan las imágenes por **vista** (cam_28_v1, cam_28_v2, cam_40). Nunca se mezclan.
2. Se eliminan las columnas constantes de esa vista.
3. Se estandarizan con `StandardScaler` (media 0, desviación 1), ajustado dentro de la vista.
4. Como variante, se proyectan con PCA hasta retener el 95 % de la varianza.

## 6. Columnas guardadas que **no** forman parte del vector

| Columna | Uso |
|---|---|
| `ocup_gt`, `n_ocup_gt` | Ocupación real anotada. Solo sirve de **referencia externa** (ARI y NMI) en la Fase 5 |
| `vista`, `camara`, `n_espacios` | Agrupación por vista y cálculo de `ocup_rel` |
| `archivo`, `ruta`, `ts`, `split`, `hash` | Identificación de la imagen |

---

## Ajustes al párrafo del artículo

El párrafo original tiene cuatro imprecisiones respecto a lo que calcula el código:

| Texto original | Lo que hace el código |
|---|---|
| «porcentaje de cajones ocupados» | Es una **fracción** entre 0 y 1 (`ocup_rel`) |
| «cantidad de vehículos» | Es la cantidad de **cajones ocupados** después del filtro, no de vehículos detectados en bruto |
| «el estacionamiento se dividió en una cuadrícula» | Se divide la **imagen** (640 × 640), no el estacionamiento |
| «proporción de vehículos en cada zona» | Es la proporción de **cajones ocupados** en cada celda, según el centro del cajón |

**Redacción propuesta:**

> Cada fotografía se transformó en un vector de 24 características, calculadas a partir de las
> detecciones de YOLO que quedaron dentro de algún cajón anotado. El primer bloque describe la
> ocupación general: número de cajones ocupados, fracción de cajones ocupados respecto a la capacidad
> de la cámara, confianza media de las detecciones y área media de las cajas detectadas, normalizada
> por el área de la imagen. El segundo bloque describe la distribución espacial: la imagen se dividió
> en una cuadrícula de 4 × 4 y, para cada celda, se calculó la proporción de los cajones ocupados cuyo
> centro cae en ella. El tercer bloque incorpora el tiempo mediante codificación cíclica: la hora del
> día y el día de la semana se proyectaron sobre el círculo unitario con funciones seno y coseno, de
> modo que instantes contiguos, como las 23:00 y las 00:00, quedan próximos. Con estos bloques se
> formaron tres conjuntos: A (ocupación y distribución espacial, 20 variables), B (A más la hora,
> 22 variables) y C (B más el día de la semana, 24 variables). Antes de agrupar, dentro de cada vista
> de cámara se eliminaron las celdas sin cajones y las variables se estandarizaron.
