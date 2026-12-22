# Ocupación relativa (`ocup_rel`) por grupo

Promedio de `ocup_rel` (fracción de espacios ocupados según YOLO y el filtro por cajas) de cada cluster de la Fase 5, para los conjuntos de características **A**, **B** y **C**.

## Cómo se calculó

- **Clusters:** `data/processed/clusters.parquet`, configuración elegida por silhouette de cada algoritmo, en el espacio original (sin PCA).
- **`ocup_rel`:** `data/processed/features.parquet`, unido por `archivo` y `vista`.
- **Conjuntos:** A = ocupación + rejilla espacial, B = A + hora, C = B + día de la semana.
- **`n`:** número de imágenes del cluster. `ruido` es el grupo de DBSCAN con etiqueta -1.
- Los números `C0`, `C1`... de cada corrida son etiquetas arbitrarias, no son comparables entre corridas.

Promedio general de la vista (igual en A, B y C, porque usan las mismas imágenes):

| Vista | Imágenes | Promedio de `ocup_rel` |
|---|---|---|
| cam_28_v1 | 286 | 0,501 |
| cam_28_v2 | 148 | 0,417 |
| cam_40 | 513 | 0,564 |

## cam_28_v1 (286 imágenes)

| Conjunto | Algoritmo | Parámetros | Promedio de `ocup_rel` por cluster (n) |
|---|---|---|---|
| A | K-Means | k=6 | 0,89 (158), **0,00 (89)**, 0,05 (14), 0,10 (16), 0,04 (6), 0,13 (3) |
| A | DBSCAN | eps=0.775, ms=5 | 0,95 (125), **0,00 (89)**, 0,04 (11), 0,07 (6), 0,04 (6), ruido 0,48 (49) |
| B | K-Means | k=5 | **0,00 (89)**, 0,88 (160), 0,05 (14), 0,04 (6), 0,10 (17) |
| B | DBSCAN | eps=1.076, ms=5 | 0,94 (131), **0,00 (89)**, 0,04 (6), 0,04 (5), 0,07 (6), 0,04 (5), ruido 0,42 (44) |
| C | K-Means | k=4 | 0,87 (161), **0,00 (89)**, 0,08 (27), 0,05 (9) |
| C | DBSCAN | eps=2.229, ms=5 | 0,90 (153), **0,00 (89)**, 0,04 (6), 0,04 (6), 0,07 (6), ruido 0,16 (26) |

## cam_28_v2 (148 imágenes)

| Conjunto | Algoritmo | Parámetros | Promedio de `ocup_rel` por cluster (n) |
|---|---|---|---|
| A | K-Means | k=9 | 0,93 (47), 0,36 (39), **0,00 (32)**, 0,15 (13), 0,21 (5), 0,08 (4), 0,08 (4), 0,04 (2), 0,04 (2) |
| A | DBSCAN | eps=1.750, ms=5 | 0,64 (92), **0,00 (32)**, ruido 0,11 (24) |
| B | K-Means | k=9 | 0,93 (47), 0,37 (34), 0,24 (17), **0,00 (23)**, 0,00 (9), 0,10 (8), 0,08 (4), 0,08 (4), 0,04 (2) |
| B | DBSCAN | eps=1.998, ms=5 | 0,63 (94), **0,00 (32)**, ruido 0,11 (22) |
| C | K-Means | k=10 | 0,93 (47), 0,41 (15), 0,31 (22), 0,23 (15), 0,20 (3), 0,08 (4), 0,08 (4), 0,05 (4), 0,04 (2), **0,00 (32)** |
| C | DBSCAN | eps=2.465, ms=5 | 0,63 (95), **0,00 (29)**, ruido 0,09 (24) |

## cam_40 (513 imágenes)

| Conjunto | Algoritmo | Parámetros | Promedio de `ocup_rel` por cluster (n) |
|---|---|---|---|
| A | K-Means | k=9 | 0,89 (298), **0,00 (90)**, 0,33 (34), 0,21 (42), 0,09 (14), 0,09 (17), 0,05 (6), 0,03 (10), 0,03 (2) |
| A | DBSCAN | eps=2.042, ms=10 | 0,86 (324), **0,00 (90)**, 0,03 (10), ruido 0,14 (89) |
| B | K-Means | k=7 | **0,00 (90)**, 0,87 (310), 0,27 (55), 0,12 (20), 0,10 (18), 0,07 (10), 0,03 (10) |
| B | DBSCAN | eps=2.592, ms=10 | 0,83 (337), **0,00 (90)**, ruido 0,10 (86) |
| C | K-Means | k=6 | 0,90 (294), **0,00 (90)**, 0,27 (57), 0,23 (31), 0,07 (31), 0,07 (10) |
| C | DBSCAN | eps=2.478, ms=5 | 0,84 (335), **0,00 (90)**, 0,03 (9), 0,05 (5), 0,05 (6), ruido 0,13 (68) |

## Lectura

- **Siempre hay un cluster "vacío"** con promedio 0,00 y el mismo tamaño en los tres conjuntos (89 en `cam_28_v1`, 90 en `cam_40`). Son las imágenes con ocupación cero.
- **Siempre hay un cluster "lleno"** con promedio de 0,83 a 0,95, que reúne a la mayor parte de las imágenes.
- **K-Means reparte el resto** en clusters de ocupación baja o media (0,03 a 0,41).
- **DBSCAN suele dejar solo 2 clusters** en `cam_28_v2` y en `cam_40` con los conjuntos A y B. Lo demás va a ruido, con promedio de 0,09 a 0,16.
- **A, B y C dan estructuras casi iguales.** Añadir hora y día apenas cambia los grupos, porque pesan poco entre las características.
- La ocupación es la variable que domina el clustering. Estos promedios muestran que los clusters se ordenan por ocupación, lo cual es esperable porque `n_ocup` y `ocup_rel` son características del conjunto.
