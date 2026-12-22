# Diagramas de flujo del proyecto (Mermaid)

Misma información que los `.puml` de esta carpeta, para verla en GitHub, Notion o la vista previa de Markdown de VS Code. Describen el código **tal como está programado hoy**: no hay retrocesos automáticos, todo regreso es manual.

Colores: azul = archivo, amarillo = punto de control humano (sin umbral en el código), naranja = aviso o rama alterna (el programa continúa), rojo = excepción (el programa se detiene).

## 0. Flujo general

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  D["Dataset PKLot en data/raw<br/>12 416 imágenes y JSON COCO"]:::arch --> F1["Fase 1 Auditoría<br/>auditoria.py"]
  F1 --> I["indice.parquet"]:::arch
  I --> F2["Fase 2 Muestra y cámaras<br/>ocupacion/data.py"]
  F2 --> M["espacios.parquet y muestra.parquet<br/>1 500 imágenes: 434 cam_28, 513 cam_40, 553 cam_100"]:::arch
  M --> H2["Revisar camaras.png<br/>¿cada cámara quedó bien asignada?"]:::humano
  H2 -->|"no: corregir camaras en default.yaml"| F2
  H2 -->|"sí"| Q30{"¿correr la Fase 3.0?"}
  Q30 -->|"sí"| F30["Fase 3.0 Comparar 11 configuraciones de YOLO<br/>sobre imágenes fuera de la muestra"]
  F30 --> H30["Elegir configuración y copiarla a yolo: en default.yaml"]:::humano
  Q30 -->|"no, se usa la fijada en el config"| QX
  H30 --> QX{"¿alguna cámara es inviable<br/>por costo en CPU o por F1 bajo?"}
  QX -->|"sí"| EX["Agregarla a excluir_camaras<br/>cam_100: la muestra pasa de 1 500 a 947"]:::aviso
  QX -->|"no"| F3A
  EX --> F3A["Fase 3a Detectar autos con YOLO<br/>splits/deteccion.py"]
  F3A --> DET["detecciones_s1280/parte_*.parquet"]:::arch
  DET --> F3B["Fase 3b Filtrar por cajas y validar<br/>estacionamiento/evaluacion.py"]
  F3B --> V["espacios_pred.parquet sin consumidor aguas abajo<br/>validacion.csv y filtro.png"]:::arch
  V --> H3["¿El detector es suficiente?<br/>MAE, sesgo, r y F1 por cámara"]:::humano
  H3 -->|"no: cambiar yolo: y la carpeta detecciones"| Q30
  H3 -->|"sí"| F4["Fase 4 Características por imagen<br/>estacionamiento/caracteristicas.py"]
  F4 --> FE["features.parquet<br/>947 filas, 24 características"]:::arch
  FE --> H4["Revisar histograma de ocup_rel"]:::humano
  H4 --> F5["Fase 5 K-Means vs DBSCAN<br/>estacionamiento/clustering.py"]
  F5 --> CL["clusters.parquet<br/>comparativa_clustering.csv y resúmenes"]:::arch
  CL --> H5["Interpretar resultados"]:::humano
  H5 -->|"cambiar características o parámetros"| F4
  H5 -->|"rehacer detección o excluir otra cámara"| Q30
  H5 -->|"resultados aceptados"| F6["Fase 6 Resultados y artículo<br/>NO implementada, solo existe su título en el visor"]:::aviso
  F6 --> VI["Visor visor.py<br/>lee resultados/faseN y abre ventanas de matplotlib"]
```

## 1. Fase 1 - Auditoría

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> A["Resolver la carpeta del dataset<br/>argumento o dataset del config"]
  A --> B["Buscar todos los .jpg con rglob"]
  B --> C["Validar cada nombre con el patrón<br/>fecha_hora_jpg.rf.hash"]
  C --> Q1{"¿hay nombres sin patrón?"}
  Q1 -->|"sí"| W1["Se listan y se descartan<br/>no entran al índice"]:::aviso
  Q1 -->|"no"| Q2
  W1 --> Q2{"¿quedó algún archivo válido?"}
  Q2 -->|"no"| E1["return sin escribir el índice<br/>la Fase 2 fallará con FileNotFoundError"]:::error
  Q2 -->|"sí"| P1["Imprimir conteo por split"]
  P1 --> P2["Imprimir duplicados por instante y fuga entre splits<br/>solo informativo: ninguna rama actúa sobre ellos"]
  P2 --> P3["Imprimir rango temporal, conteo por mes y por hora"]
  P3 --> P4["Medir tamaños en una muestra de 300 imágenes"]
  P4 --> P5["Contar los archivos que no son .jpg"]
  P5 --> Q3{"¿pyarrow disponible?"}
  Q3 -->|"sí"| G1["Guardar data/interim/indice.parquet"]:::arch
  Q3 -->|"no"| G2["Guardar indice.csv<br/>camino sin salida: la Fase 2 solo lee parquet"]:::aviso
  G1 --> H["Revisar la salida impresa"]:::humano
  G2 --> H
  H --> N(["Siguiente: Fase 2"])
```

## 2. Fase 2 - Orden, cámaras y muestra

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> A["Cargar configs/default.yaml"]
  A --> Q1{"¿existe indice.parquet?"}
  Q1 -->|"no"| E1["FileNotFoundError<br/>lanzar antes la Fase 1"]:::error
  Q1 -->|"sí"| B["Leer el índice y deduplicar por instante<br/>prioridad test, valid, train"]
  B --> C["leer_coco recorre train, valid y test"]
  C --> Q2{"¿falta el JSON de algún split?"}
  Q2 -->|"sí"| W1["Se salta en silencio"]:::aviso
  Q2 -->|"no"| Q3
  W1 --> Q3{"¿no hay ningún JSON?"}
  Q3 -->|"sí"| E2["Tabla de espacios vacía<br/>KeyError al numerar los espacios"]:::error
  Q3 -->|"no"| G1["Guardar espacios.parquet<br/>711 856 cajas anotadas"]:::arch
  G1 --> D["Resumir etiquetas por imagen<br/>n_ocup_gt, n_total_gt y ocup_gt"]
  D --> E["Asignar la cámara según el número de espacios<br/>28, 40 o 100 en el config"]
  E --> Q4{"¿el número de espacios corresponde a una cámara?"}
  Q4 -->|"no"| Q5{"¿la fecha cae en el rango de alguna cámara?"}
  Q5 -->|"sí"| W2["Hereda esa cámara"]:::aviso
  Q5 -->|"no"| W3["Queda como ?"]:::aviso
  Q4 -->|"sí"| Q6
  W2 --> Q6
  W3 --> Q6{"¿hay imágenes con cámara ?"}
  Q6 -->|"sí"| W4["Solo se imprime un aviso<br/>esas imágenes siguen hacia la muestra"]:::aviso
  Q6 -->|"no"| F
  W4 --> F["Excluir las imágenes con 0 espacios anotados<br/>las que no aparecen en el JSON no se excluyen"]
  F --> G["Muestrear n=1 500 proporcional por cámara<br/>semilla 42"]
  G --> G2["Guardar muestra.parquet<br/>434 cam_28, 513 cam_40, 553 cam_100"]:::arch
  G2 --> G3["Guardar resultados/fase2/camaras.png"]:::arch
  G3 --> H["¿Cada cámara quedó bien asignada?"]:::humano
  H -->|"no"| R["Editar camaras en default.yaml y relanzar la Fase 2"]:::humano
  R --> A
  H -->|"sí"| N(["Siguiente: Fase 3<br/>cam_100 se quita al cargar la muestra en las fases 3 a 5"])
```

## 3.0 Fase 3.0 - Elegir detector (opcional)

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> Q1{"¿existe muestra.parquet?"}
  Q1 -->|"no"| E1["FileNotFoundError<br/>lanzar antes la Fase 2"]:::error
  Q1 -->|"sí"| A["Armar el conjunto de desarrollo<br/>imágenes con espacios anotados que NO están en la muestra<br/>incluye cam_100"]
  A --> B["Asignar vista y tomar n imágenes por vista<br/>por defecto 30"]
  B --> Q2{"¿alguna vista tiene menos de n imágenes?"}
  Q2 -->|"sí"| E2["ValueError en groupby.sample"]:::error
  Q2 -->|"no"| C["Tomar la siguiente de las 11 configuraciones"]
  C --> Q3{"¿hay caché con las mismas rutas?"}
  Q3 -->|"sí"| K1["Reutilizar det_desarrollo/config.parquet"]:::arch
  Q3 -->|"no"| Y["Cargar YOLO y medir segundos por imagen"]
  Y --> Q4{"¿faltan los pesos y no hay internet?"}
  Q4 -->|"sí"| E3["Falla la descarga de pesos"]:::error
  Q4 -->|"no"| K2["Guardar caché en det_desarrollo"]:::arch
  K1 --> V["validar_conteo por vista<br/>F1 de la clase ocupado"]
  K2 --> V
  V --> Q5{"¿quedan configuraciones?"}
  Q5 -->|"sí"| C
  Q5 -->|"no"| T["comparativa_detectores.csv y .png<br/>det_desarrollo/detalle.csv"]:::arch
  T --> H["Elegir configuración<br/>no hay umbral automático"]:::humano
  H --> Q6{"¿alguna configuración rinde bien en todas las vistas?"}
  Q6 -->|"sí"| R1["Copiarla a yolo: en default.yaml<br/>y cambiar la carpeta detecciones"]:::humano
  Q6 -->|"no"| Q7{"¿rinde bien en algunas vistas?"}
  Q7 -->|"sí"| R2["Excluir la vista mala en excluir_camaras<br/>caso real: cam_100, F1 de 0.08 o menos y costo alto en CPU<br/>la muestra pasa de 1 500 a 947"]:::aviso
  R2 --> R3["Copiar la mejor configuración a yolo: en default.yaml"]:::humano
  Q7 -->|"ninguna"| E4["El código no define este camino<br/>habría que cambiar de modelo o ajustar YOLO"]:::error
  R1 --> N(["Siguiente: Fase 3a"])
  R3 --> N
```

## 3a. Fase 3a - Detectar autos con YOLO

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> A["Cargar la muestra y quitar excluir_camaras<br/>cam_100: 1 500 imágenes pasan a 947"]
  A --> Q1{"¿se pasó el argumento n?"}
  Q1 -->|"sí"| W1["Prueba de tiempo: solo las primeras n imágenes<br/>la muestra queda parcial"]:::aviso
  Q1 -->|"no"| B
  W1 --> B["Leer los lotes ya guardados<br/>una imagen sin autos también cuenta como procesada"]
  B --> C["pendientes = rutas que no están en procesadas"]
  C --> Q2{"¿hay pendientes?"}
  Q2 -->|"no"| W2["Imprimir Nada pendiente y terminar<br/>si cambiaste modelo, imgsz o conf sin cambiar la carpeta<br/>se reutilizan detecciones viejas sin avisar"]:::aviso
  Q2 -->|"sí"| Q3{"¿existen los pesos en modelos/?"}
  Q3 -->|"no"| Q4{"¿hay internet?"}
  Q4 -->|"no"| E1["Falla la descarga de pesos"]:::error
  Q4 -->|"sí"| D1["Descargar yolo11s.pt a modelos/"]:::arch
  Q3 -->|"sí"| L
  D1 --> L["Cargar YOLO"]
  L --> LT["Tomar el siguiente lote de 16 imágenes"]
  LT --> R["Leer las imágenes con OpenCV"]
  R --> Q5{"¿hay mosaico?"}
  Q5 -->|"sí"| M["Añadir recortes ampliados n por n"]
  Q5 -->|"no"| Y
  M --> Y["Correr YOLO en CPU<br/>imgsz, conf y clases 2 y 7 del config"]
  Y --> Q6{"¿imagen ilegible o interrupción con Ctrl+C?"}
  Q6 -->|"sí"| E2["Se pierde solo el lote en curso<br/>los lotes anteriores quedan guardados<br/>relanzar la fase continúa donde quedó"]:::error
  Q6 -->|"no"| Q7{"¿hay mosaico y detecciones?"}
  Q7 -->|"sí"| NM["Fusionar cajas con NMS"]
  Q7 -->|"no"| V
  NM --> V["Imagen sin detecciones: una fila con valores vacíos"]
  V --> G["Guardar parte_NNNNN.parquet"]:::arch
  G --> Q8{"¿quedan lotes?"}
  Q8 -->|"sí"| LT
  Q8 -->|"no"| P["Imprimir imágenes procesadas, tiempo total y por imagen"]
  P --> N(["Siguiente: Fase 3b"])
```

## 3b. Fase 3b - Filtrar por cajas y validar

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> A["Cargar la muestra sin las cámaras excluidas"]
  A --> B["Quedarse con las imágenes que ya pasaron por YOLO<br/>imprimir cuántas son"]
  B --> Q1{"¿la Fase 3a quedó incompleta?"}
  Q1 -->|"sí"| W1["Se evalúa solo lo procesado<br/>no se avisa que el resultado es parcial"]:::aviso
  Q1 -->|"no"| Q2
  W1 --> Q2{"¿faltan detecciones o espacios.parquet?"}
  Q2 -->|"sí"| E1["Error al leer los archivos previos<br/>lanzar antes las fases 2 y 3a"]:::error
  Q2 -->|"no"| C["Cargar detecciones y mapa de espacios"]
  C --> Q3{"¿hay imágenes sin espacios anotados?"}
  Q3 -->|"sí"| W2["Aviso y se excluyen de la validación"]:::aviso
  Q3 -->|"no"| D
  W2 --> D["emparejar: asignar cada detección al espacio<br/>cuya caja contiene su centro"]
  D --> Q4{"¿el centro cae en varias cajas?"}
  Q4 -->|"sí"| X1["Gana la de centro más cercano"]
  Q4 -->|"no"| Q5
  X1 --> Q5{"¿el centro cae fuera de todos los espacios?"}
  Q5 -->|"sí"| W3["La detección se descarta<br/>calles, autos fuera del estacionamiento"]:::aviso
  Q5 -->|"no"| F
  W3 --> F["Espacio con al menos una detección = ocupado<br/>sin detecciones = vacío"]
  F --> G["Comparar contra ocupado_gt<br/>MAE, sesgo, r, exactitud, precisión, recall y F1<br/>por cámara y TOTAL"]
  G --> H["validacion.csv<br/>espacios_pred.parquet sin consumidor aguas abajo<br/>filtro.png con una imagen por cámara"]:::arch
  H --> Q6["¿El detector es suficiente<br/>para construir lo siguiente?"]:::humano
  Q6 -->|"sí"| N(["Siguiente: Fase 4"])
  Q6 -->|"no"| R["Volver a la Fase 3.0 o 3a con otra configuración<br/>cambiar yolo: y la carpeta detecciones"]:::humano
```

## 4. Fase 4 - Características por imagen

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> A["Cargar la muestra sin las cámaras excluidas"]
  A --> Q1{"¿hay imágenes que no pasaron por YOLO?"}
  Q1 -->|"sí"| W1["Aviso: se excluyen y la fase continúa<br/>el resultado queda parcial"]:::aviso
  Q1 -->|"no"| Q2
  W1 --> Q2{"¿existen espacios.parquet y las detecciones?"}
  Q2 -->|"no"| E1["Error al leer los archivos previos"]:::error
  Q2 -->|"sí"| B["asignar_vista: firma de cajas redondeadas por imagen"]
  B --> Q3{"¿una cámara tiene más de una firma de cajas?"}
  Q3 -->|"sí"| V1["Se divide en vistas _v1, _v2 por fecha<br/>caso real: cam_28"]
  Q3 -->|"no"| V2["La vista conserva el nombre de la cámara"]
  V1 --> C["emparejar detecciones con los espacios<br/>se descartan las que caen fuera"]
  V2 --> C
  C --> D["Contar por imagen<br/>n_ocup, n_espacios y ocup_rel"]
  D --> Q4{"¿la imagen no tiene espacios ocupados?"}
  Q4 -->|"sí"| W2["conf_media y area_media quedan en 0<br/>las 16 celdas de la rejilla quedan en 0"]:::aviso
  Q4 -->|"no"| X["Confianza media, área media<br/>y fracción de ocupados por celda 4 por 4"]
  W2 --> T["Hora y día en forma cíclica<br/>seno y coseno"]
  X --> T
  T --> G["Guardar features.parquet<br/>24 características más identificación y referencias reales"]:::arch
  G --> P["Imprimir resumen por vista<br/>y columnas constantes por vista"]
  P --> F["resultados/fase4: resumen.csv<br/>ocupacion_rel.png, ocupacion_por_hora.png y rejilla_media.png"]:::arch
  F --> H["Revisar el histograma de ocup_rel<br/>según el plan: si todo queda pegado a 0 o a 1, revisar capacidad"]:::humano
  H --> Q5{"¿la distribución es razonable?"}
  Q5 -->|"sí"| N(["Siguiente: Fase 5"])
  Q5 -->|"no"| R["Volver a la Fase 3 si el problema es el detector<br/>o a la Fase 2 si es la asignación de cámaras"]:::humano
```

## 5. Fase 5 - K-Means vs DBSCAN

```mermaid
flowchart TD
  classDef arch fill:#CFE3FF,stroke:#52514e
  classDef humano fill:#FFF3B0,stroke:#52514e
  classDef aviso fill:#FFD8A8,stroke:#52514e
  classDef error fill:#F8B4B4,stroke:#52514e

  S(["Inicio"]) --> Q1{"¿existe features.parquet?"}
  Q1 -->|"no"| E1["FileNotFoundError<br/>lanzar antes la Fase 4"]:::error
  Q1 -->|"sí"| A["Leer las características y quitar excluir_camaras<br/>947 imágenes en 3 vistas"]
  A --> B["Tomar la siguiente combinación<br/>vista × conjunto A, B o C × espacio original o PCA 95 %"]
  B --> C["preparar: quitar columnas constantes de la vista<br/>escalar y aplicar PCA si toca"]
  C --> D["K-Means para k de 2 a 10<br/>tiempo mediano de 3 corridas y memoria en una aparte"]
  D --> E["Para min_samples 5, 10 y 20:<br/>k-distancias, eps en percentiles 80, 85, 90 y 95 sin repetir<br/>y DBSCAN con cada eps"]
  E --> Q2{"¿DBSCAN encontró un k fuera de 2 a 10?"}
  Q2 -->|"sí"| K["K-Means extra con ese k"]
  Q2 -->|"no"| W1["No se activa nunca<br/>DBSCAN encontró como máximo 9 clusters"]:::aviso
  K --> M
  W1 --> M["Calcular métricas de cada corrida"]
  M --> Q3{"¿la corrida tiene 2 o más clusters?"}
  Q3 -->|"no"| W2["Sin métricas internas<br/>solo ARI y NMI"]:::aviso
  Q3 -->|"sí"| Q4
  W2 --> Q4{"¿quedan combinaciones?"}
  Q4 -->|"sí"| B
  Q4 -->|"no"| SEL["seleccionar: dejar corridas con 2 o más clusters y silhouette<br/>DBSCAN además con ruido de 50 % o menos"]
  SEL --> Q5{"¿un algoritmo no tiene ninguna corrida válida<br/>en una vista, conjunto y espacio?"}
  Q5 -->|"sí"| W3["Esa fila desaparece de la selección<br/>figura PCA: sin solución válida<br/>figura ARI: barra en 0"]:::aviso
  Q5 -->|"no"| G
  W3 --> G["Mejor corrida de cada algoritmo por silhouette<br/>más K-Means con el k del DBSCAN elegido"]
  G --> O1["clusters.parquet y comparativa_clustering.csv<br/>resumen.csv y resumen_pca95.csv"]:::arch
  O1 --> O2["kmeans_barrido.png, dbscan_kdistancias.png<br/>comparacion_ari.png y pca_clusters.png"]:::arch
  O2 --> H["Interpretar resultados y limitaciones"]:::humano
  H --> Q6{"¿los resultados sirven?"}
  Q6 -->|"sí"| N["Siguiente: Fase 6 (no implementada)"]:::aviso
  Q6 -->|"no"| R["Volver a la Fase 4 para cambiar características<br/>o a la Fase 3 para cambiar el detector o las cámaras"]:::humano
```
