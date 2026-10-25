# Ocupación de estacionamientos

## Introducción

Este proyecto parte de fotos tomadas por cámaras de seguridad en estacionamientos (dataset **PKLot**, 12 416 imágenes) y busca responder dos preguntas:

1. **¿Cuántos espacios están ocupados en cada foto?** Para eso se usa un detector de autos (YOLO) y se comprueba qué tan bien acierta contra las anotaciones hechas por personas.
2. **¿Se pueden agrupar las fotos parecidas entre sí?** Por ejemplo "casi vacío", "medio lleno" o "lleno". Para eso se comparan dos métodos de agrupación, **K-Means** y **DBSCAN**.

El trabajo se divide en cinco fases. Cada fase lee lo que dejó la anterior y guarda lo suyo:

```
Fase 1          Fase 2            Fase 3                 Fase 4           Fase 5
Auditoría  →  Muestra y     →  YOLO detecta      →  Ficha numérica  →  Agrupación
(inventario)  mapa de          autos y se filtra     por foto           K-Means vs
              espacios         con el mapa           (ocupación,        DBSCAN
                               (98 % de acierto)     zonas, hora)
 indice.parquet → muestra + espacios → espacios_pred → features.parquet → clusters.parquet
```

- Los archivos intermedios se guardan en `data/` (no se sube a git).
- Las figuras y tablas de cada fase se guardan en `resultados/faseN/`.
- El **mapa de espacios de la Fase 2** se usa en las Fases 3, 4 y 5. Si ese mapa falla, fallan las fases que dependen de él.

### Estructura del proyecto

```
Ocupacion-estacionamientos/
├── configs/default.yaml                      ← ajustes de todo el proyecto
├── exploracion_analisis_inicial_dataset/     ← Fase 1
├── src/ocupacion_estacionamientos/
│   ├── ocupacion/data.py                     ← Fase 2
│   ├── splits/comparar_detectores.py         ← Fase 3 (elegir detector)
│   ├── splits/deteccion.py                   ← Fase 3 (detectar)
│   ├── estacionamiento/evaluacion.py         ← Fase 3 (filtrar y validar)
│   ├── estacionamiento/caracteristicas.py    ← Fase 4
│   ├── estacionamiento/clustering.py         ← Fase 5
│   └── visor.py                              ← muestra las figuras y tablas
├── data/                                     ← datos crudos y archivos intermedios
├── modelos/                                  ← pesos de YOLO (se descargan solos)
└── resultados/                               ← figuras (.png) y tablas (.csv) por fase
```

---

## `configs/default.yaml`: el tablero de control

**¿Qué hace?** Es el archivo de ajustes. Todos los programas lo leen para saber dónde están los archivos y con qué parámetros trabajar. Así no hay rutas ni números escritos dentro del código.

**¿En qué consiste?** En cuatro bloques:

- **Rutas:** dónde está el dataset y dónde se guarda lo que produce cada fase (índice, muestra, detecciones, características, clusters).
- **Muestra y cámaras:** usa 1 500 imágenes (`muestra_n`). Reconoce las cámaras por su número de espacios (28, 40 o 100) y deja fuera a `cam_100` (`excluir_camaras`), porque mira desde arriba y el detector no reconoce sus autos.
- **YOLO:** el detector de autos. Usa el modelo `yolo11s`, con la imagen a 1280 px y una confianza mínima de 0.10. Cuenta solo autos y camiones.
- **Clustering:** cuántos grupos probar (de 2 a 10), cuántas combinaciones probar en DBSCAN y cuánto "ruido" tolerar (máximo 50 %).

Además fija una **semilla (42)** para que los resultados se repitan idénticos.

> **Analogía:** es la tarjeta de configuración de una receta. Dice qué ingredientes (rutas) y qué temperaturas (parámetros) usar. Con la misma tarjeta sale siempre el mismo platillo.

---

## Preparación (una sola vez)

Hace falta tener [uv](https://docs.astral.sh/uv/) instalado. Todos los comandos se escriben en una terminal **situada en la carpeta raíz del proyecto** (`Ocupacion-estacionamientos/`, donde está `pyproject.toml`):

```powershell
cd Ocupacion-estacionamientos
uv sync
```

Luego hay que dejar el dataset PKLot (export de Roboflow, descargado de Kaggle) descomprimido en `data/raw/`, de modo que exista la carpeta indicada en `dataset` de `configs/default.yaml` (por defecto `data/raw/archive (3)/`) con las subcarpetas `train/`, `valid/` y `test/`.

Los pesos de YOLO se descargan solos la primera vez que se usan y se guardan en `modelos/`.

> Las fases se ejecutan **en orden**: cada una necesita los archivos que genera la anterior. Después de cada una se pueden revisar sus resultados con el visor (ver el final de este documento).

---

## Fase 1: Auditoría del dataset

**¿Qué hace?** Hace un inventario del material antes de empezar.

**¿En qué consiste?** Recorre las 12 416 fotos y saca la fecha y la hora de cada nombre de archivo. Revisa si hay fotos repetidas o "filtradas" entre los grupos de entrenamiento y prueba. También cuenta fotos por mes y por hora, y revisa los tamaños.

**¿Qué resultados genera y para qué?** Un **índice** (`data/interim/indice.parquet`): una lista de todas las fotos con su ruta, su grupo (train/valid/test) y su fecha. Sirve para saber con qué material se cuenta y descartar sorpresas.

**¿Cómo se conecta?** Es el punto de partida. La Fase 2 trabaja sobre este índice.

> **Analogía:** contar y catalogar lo que hay en la bodega antes de empezar a cocinar.

**Cómo ejecutarla** (desde la raíz del proyecto):

```powershell
uv run python exploracion_analisis_inicial_dataset/auditoria.py
```

---

## Fase 2: Orden, cámaras y muestra

**¿Qué hace?** Limpia el índice, identifica de qué cámara es cada foto y elige un grupo de fotos para trabajar.

**¿En qué consiste?**

1. Se queda con una sola foto por instante, sin repetidos.
2. Lee las anotaciones humanas del dataset: una caja por cada espacio, marcado como "ocupado" o "vacío" (711 856 cajas).
3. Identifica la cámara por su número de espacios (28, 40 o 100).
4. Descarta las fotos que no tienen espacios anotados.
5. Toma una **muestra de 1 500 fotos**, repartida proporcionalmente entre las cámaras.

**¿Qué resultados genera y para qué?**

- `muestra.parquet`: las 1 500 fotos elegidas (434 de cam_28, 513 de cam_40 y 553 de cam_100).
- `espacios.parquet`: el **mapa de espacios**, con la posición de cada cajón de estacionamiento.
- `resultados/fase2/camaras.png`: una imagen de control para comprobar que cada cámara se asignó bien.

Sirven para trabajar con una muestra manejable. El mapa de espacios se usa en todas las fases siguientes.

**¿Cómo se conecta?** Recibe el índice de la Fase 1 y entrega la muestra y el mapa de espacios a la Fase 3.

> **Analogía:** de toda la bodega escoges una canasta representativa y apuntas dónde está cada estante.

**Cómo ejecutarla** (desde la raíz del proyecto):

```powershell
uv run python -m ocupacion_estacionamientos.ocupacion.data
```

---

## Fase 3: Detectar autos y comprobar que funciona

**¿Qué hace?** Cuenta los autos de cada foto y verifica que el conteo sea confiable.

**¿En qué consiste?** Tiene tres pasos:

- **3.0 Elegir el detector.** Se probaron 11 versiones de YOLO (modelos chicos, medianos y con zoom) en fotos que *no* están en la muestra, para no "hacer trampa". Ganó `yolo11s` a 1280 px con confianza 0.10: F1 de 0.99 en cam_28 y cam_40. Con cam_100 todas fallan (F1 ≤ 0.08), y por eso esa cámara queda fuera.
- **3a. Detectar.** YOLO recorre las fotos de la muestra y marca cada auto con una caja. Guarda su trabajo por lotes y se puede interrumpir y reanudar sin perder lo hecho.
- **3b. Filtrar y validar.** YOLO también ve autos en la calle o fuera del estacionamiento. El **filtro** asigna cada auto al espacio que contiene su centro: si un espacio tiene un auto, está "ocupado". Los autos que caen fuera de todo espacio se descartan. Después se compara el resultado con lo que anotaron las personas.

**¿Qué resultados genera y para qué?**

- `espacios_pred.parquet`: qué espacios están ocupados según el sistema.
- `resultados/fase3/`: `comparativa_detectores.csv/.png`, `validacion.csv` y `filtro.png`.
- **Cifra clave:** sin el filtro, el conteo se equivoca en unos **21 espacios** por foto. Con el filtro, en menos de **1**. Acierta el estado de **98 de cada 100 espacios** (F1 = 0.98).

Sirven para demostrar que la detección es confiable antes de construir nada encima.

**¿Cómo se conecta?** Recibe la muestra y el mapa de la Fase 2. Entrega las detecciones filtradas (qué auto está en qué espacio) a la Fase 4.

> **Analogía:** contratas a un vigilante (YOLO) que cuenta autos. Como también cuenta los de la calle, le das un plano con los cajones y solo vale lo que está dentro de una raya. Luego revisas su conteo contra el de una persona.

**Cómo ejecutarla** (desde la raíz del proyecto, en este orden):

```powershell
# 3.0 Comparar detectores (opcional: la configuración ganadora ya está fijada en default.yaml).
#     El número es cuántas imágenes usar por vista; por defecto 30.
uv run python -m ocupacion_estacionamientos.splits.comparar_detectores 30

# 3a. Detectar autos en la muestra.
#     Puede tardar horas. Se puede cancelar y volver a lanzar: continúa donde se quedó.
#     Para una prueba rápida de tiempo, agrega el número de imágenes: ... deteccion 50
uv run python -m ocupacion_estacionamientos.splits.deteccion

# 3b. Filtrar con el mapa de espacios y validar contra las anotaciones
uv run python -m ocupacion_estacionamientos.estacionamiento.evaluacion
```

---

## Fase 4: Convertir cada foto en una ficha de números

**¿Qué hace?** Resume cada foto en una fila de números que describe su situación.

**¿En qué consiste?** Cada ficha contiene:

- **Cuántos espacios están ocupados**, en cantidad y en porcentaje.
- **Qué tan seguro estaba YOLO** y qué tan grandes eran los autos.
- **Dónde están los ocupados**: se divide la foto en una cuadrícula de 4×4 y se mide qué parte cae en cada celda.
- **La hora y el día**, codificados como ciclo, para que las 23:00 queden "cerca" de las 00:00.

Con esas columnas se arman **3 conjuntos**: A (sin tiempo), B (con hora) y C (con hora y día). Como cam_28 cambió de ángulo a mitad del dataset, se separa en dos **vistas** (`cam_28_v1` y `cam_28_v2`). Las vistas distintas nunca se mezclan.

**¿Qué resultados genera y para qué?**

- `features.parquet`: 947 fichas, de cam_28 (dos vistas) y cam_40.
- `resultados/fase4/`: gráficas de ocupación predicha frente a real, ocupación por hora del día y mapas de calor por zonas.

Sirven para que los algoritmos de agrupación trabajen con números y no con fotos. Las gráficas muestran además que lo predicho coincide con lo real.

**¿Cómo se conecta?** Recibe las detecciones de la Fase 3 y entrega las fichas a la Fase 5. Las respuestas reales se guardan en la ficha solo para evaluar después. Nunca se usan para agrupar.

> **Analogía:** es como el **formulario de inspección** que llena el vigilante después de cada ronda. En vez de entregar la foto completa, responde siempre las mismas preguntas: ¿cuántos cajones están llenos?, ¿en qué zona?, ¿a qué hora? Como todas las rondas se registran con el mismo formulario, después se pueden comparar y ordenar entre sí con facilidad.

**Cómo ejecutarla** (desde la raíz del proyecto):

```powershell
uv run python -m ocupacion_estacionamientos.estacionamiento.caracteristicas
```

---

## Fase 5: Agrupar fichas parecidas (K-Means contra DBSCAN)

**¿Qué hace?** Agrupa las fichas por parecido, sin decirles qué buscar, y compara dos métodos.

**¿En qué consiste?**

- **K-Means** reparte todas las fichas en *k* grupos y no deja a nadie fuera.
- **DBSCAN** forma grupos donde hay muchas fichas juntas y marca como "ruido" a las que no encajan con nadie.
- Se prueban muchas configuraciones por vista y por conjunto (A/B/C). Todo se repite también con una versión comprimida de los datos (PCA).
- La mejor configuración se elige con una nota de calidad interna (*silhouette*), sin mirar las respuestas reales.
- Después se compara con dos referencias reales: el **nivel de ocupación** (bajo, medio, alto) y la **franja horaria** (mañana, mediodía, tarde). También se mide el tiempo y la memoria que usa cada método.

**¿Qué resultados genera y para qué?**

- `clusters.parquet`: a qué grupo quedó cada foto (17 046 etiquetas).
- `comparativa_clustering.csv` con todas las corridas, y en `resultados/fase5/`: `resumen.csv`, `resumen_pca95.csv` y 4 gráficas (barrido de k, k-distancias, comparación con las referencias y mapa PCA de los grupos).

Sirven para saber qué método agrupa mejor y si los grupos tienen sentido.

**Hallazgos principales:**

- En cam_28_v1 y cam_40, los grupos coinciden bastante con el nivel de ocupación real (ARI ≈ 0.6–0.7).
- Con la franja horaria casi no coinciden (≈ 0): los grupos separan "qué tan lleno está", no "a qué hora es".
- DBSCAN obtiene mejor nota interna y es más rápido, pero deja fuera cerca del 15 % de las fotos como ruido.
- En cam_28_v2 los grupos son débiles.

**¿Cómo se conecta?** Recibe las fichas de la Fase 4. Es la fase final: deja las etiquetas de grupo y las tablas comparativas como producto del proyecto.

> **Analogía:** tienes un montón de fotos sueltas y las ordenas en pilas por parecido. K-Means pone todas las fotos en alguna pila. DBSCAN solo arma pilas donde hay muchas parecidas juntas y deja aparte las raras.

**Cómo ejecutarla** (desde la raíz del proyecto):

```powershell
uv run python -m ocupacion_estacionamientos.estacionamiento.clustering
```

---

## Ver los resultados

Cada fase guarda sus figuras y tablas en `resultados/faseN/`. El visor las abre en ventanas de matplotlib (desde la raíz del proyecto):

```powershell
# Todas las fases
uv run python -m ocupacion_estacionamientos.visor

# Solo algunas, por ejemplo la 3 y la 5
uv run python -m ocupacion_estacionamientos.visor 3 5
```

## Nota sobre el directorio de ejecución

Los programas calculan las rutas a partir de la raíz del proyecto, así que funcionan aunque se lancen desde otra carpeta. Aun así, conviene ejecutar `uv` **dentro de `Ocupacion-estacionamientos/`**, porque ahí está el `pyproject.toml` que `uv` necesita para encontrar el entorno y las dependencias.
