# PostureAI · Corrección postural con visión computacional

Clasificación de técnica **correcta / dudosa / incorrecta** en **sentadilla, curl de bíceps y abdominales** a partir de video, usando pose preentrenada (YOLO11m-pose) y una GRU bidireccional pequeña.

> Proyecto final · Visión Computacional con Deep Learning (2026-2) · Profesor: Nicolas Llanos Neuta
> **Autores:** Michel Burgos y Juan David Daza

---

## Resumen

Quien entrena solo no recibe corrección en el momento, y una mala técnica repetida puede terminar en lesión. Este proyecto recibe el video de una persona entrenando y le avisa si su ejecución parece correcta, dudosa o incorrecta.

El pipeline combina:

1. **Pose preentrenada:** YOLO11m-pose extrae 15 puntos (hombros, codos, muñecas, caderas, rodillas, tobillos, nariz y orejas).
2. **Características:** puntos normalizados (centrados en caderas, escalados por largo del torso), 9 ángulos articulares, inclinación de torso y cabeza, y velocidades.
3. **Ventanas:** 96 frames (~12.8 s, ≈3 repeticiones), salto de 48.
4. **Clasificador:** GRU bidireccional pequeña y regularizada (con adversario de sujeto) que estima P(incorrecta).
5. **Decisión por umbrales:** la probabilidad se convierte en un aviso y una acción (*continuar*, *revisar*, *detener y corregir*).

```
Video → YOLO11m-pose → características → ventanas (96) → GRU → umbrales → JSON → aviso en pantalla (Gradio)
```

## Dataset

- 450 videos de 25 sujetos (3 ejercicios × 3 vistas × correcto/incorrecto), 1005 ventanas.
- Fuente original: [Mendeley Data](https://data.mendeley.com/datasets/kgbb3yn47p/2). Consulta allí la licencia y la forma de citarlo.
- **El dataset no se incluye en este repositorio.** El notebook lo descarga desde una carpeta de Google Drive (`DRIVE_FOLDER_ID`).
- Estructura esperada: `ejercicio/good|bad/subject_NNN_ejercicio_calidad_vista.mp4`.

## Resultados

Validación cruzada de 5 particiones **agrupada por sujeto** (cada sujeto se predice con un modelo que no lo vio), resultados por video con umbral principal 0.625:

| Métrica | Valor |
|---|---|
| Exactitud | 0.636 |
| F1 macro | 0.630 |
| AUC (video) | 0.700 |
| Recall "incorrecta" | 0.760 |
| Recall "correcta" | 0.511 |

| Ejercicio | Exactitud | Recall incorrecta | Recall correcta |
|---|---|---|---|
| abs | 0.680 | 0.800 | 0.560 |
| bicep_curl | 0.567 | 0.747 | 0.387 |
| squat | 0.660 | 0.733 | 0.587 |

El sistema prioriza **no dejar pasar errores** (peso 2 a la clase "incorrecta"), a costa de más falsas alarmas. Funciona como **alerta temprana de apoyo, no como sustituto de un entrenador**.

### Limitaciones

- Solo 25 sujetos: la variación entre sujetos es grande (exactitud por sujeto de 0.39 a 1.00).
- La etiqueta es por video, no por repetición.
- No hay un conjunto de prueba independiente; las métricas salen de la validación cruzada.
- El curl de bíceps es el ejercicio más débil (exactitud cercana al azar).
- El aporte del modelo temporal frente a una regresión logística es modesto (AUC 0.700 vs 0.681).

## Cómo ejecutarlo

1. **Entorno:** Python 3, GPU recomendada (funciona en CPU, pero mucho más lento). El notebook detecta Lightning Studio, Google Colab o local y crea la carpeta `PostureAI`.
2. **Dependencias:** se instalan en la primera celda (`ultralytics`, `scikit-learn`, `pandas`, `tqdm`, `gdown`, y `gradio` para la demo). También se usan `torch`, `numpy`, `matplotlib` y `opencv`.
3. **Ejecución:** abre `proyecto_final_posturaIA_Michel_Burgos_Juan_David_Daza.ipynb` y corre las celdas **de arriba hacia abajo**. La extracción de pose es la parte más lenta; guarda caché `.npy` y se puede reanudar.
4. **Reproducibilidad:** `SEED = 42`, particiones deterministas.
5. **Salida:** el modelo se guarda en `PostureAI/salidas/modelo_postura.pt` (pesos, normalización, umbrales y metadatos) y la sección final lo recarga para la demo de inferencia y la app en Gradio.

## App en Gradio

Al final del notebook hay una aplicación web (Gradio) que usa el modelo guardado para analizar un video y mostrar el resultado en pantalla.

### Cómo lanzarla

1. Corre el notebook hasta la sección 6 para que exista `PostureAI/salidas/modelo_postura.pt`.
2. Ejecuta la celda **"6b. Aplicación en Gradio"**. Instala `gradio`, carga el modelo y llama a `demo_app.launch(share=True)`.
3. Abre el enlace local o el enlace público temporal (`share=True`) que imprime la celda.

El código detecta si tienes Gradio 5 o Gradio 6 (en la 6, `theme` y `css` pasan a `launch()`), así que funciona con ambas.

### Cómo se usa

1. **Sube un video** de cuerpo completo (`.mp4`).
2. **Elige el ejercicio:** Sentadilla, Curl de bíceps o Abdominales.
3. **Elige la vista de la cámara** (frontal, lateral o diagonal, según las vistas del dataset).
4. Pulsa **"Analizar técnica"**.

### Qué muestra

| Elemento | Descripción |
|---|---|
| **Aviso** | Estado (*correcta*, *dudosa* o *incorrecta*), mensaje y acción para el usuario |
| **Medidor** | Probabilidad de ejecución incorrecta sobre las tres zonas de color, con la posición exacta marcada |
| **Ángulos medios** | Rodillas, caderas, codos, hombros, cuello e inclinación del torso, en grados |
| **Fotograma** | Cuadro central del video analizado |
| **Gráfica por ventana** | P(incorrecta) de cada ventana de ~12.8 s, coloreada según la zona |
| **Detalle técnico (JSON)** | Salida completa del pipeline (desplegable) |

### Qué pasa por detrás

```
video subido → extract() [YOLO11m-pose, 15 puntos]
            → ¿hay persona en más de la mitad de los frames?  no → "sin_persona"
            → recorte de 3 s al inicio y al final
            → features() [puntos normalizados, ángulos, velocidades] + one-hot de ejercicio y vista
            → ventanas de 96 frames (salto 48), normalizadas con la media y desviación del entrenamiento
            → GRU → P(incorrecta) por ventana → promedio
            → comparación con los umbrales → estado, mensaje y acción (JSON)
```

La función `analizar_video()` hace todo este recorrido y la función `interfaz()` conecta su resultado con los componentes visuales.

### Cómo se decide el aviso

La probabilidad promedio de las ventanas se compara con los umbrales guardados en el modelo (calculados en la Fase 5):

| Probabilidad | Estado | Acción |
|---|---|---|
| ≤ 0.575 (umbral bajo) | `correcta` | **Continuar:** "Técnica correcta. Sigue así." |
| entre 0.575 y 0.70 | `dudosa` | **Revisar:** "revisa tu postura en la próxima repetición." |
| ≥ 0.70 (umbral alto) | `incorrecta` | **Detener y corregir:** "detente y corrige antes de continuar para evitar una lesión." |
| no hay persona visible | `sin_persona` | **Reubicarse:** "colócate de cuerpo completo frente a la cámara." |

Los umbrales se leen del archivo del modelo, así que si reentrenas, la app usa los nuevos valores automáticamente.

### Ejemplo de salida JSON

```json
{
  "ejercicio": "squat",
  "vista": "diagonal",
  "estado": "incorrecta",
  "accion": "detener_y_corregir",
  "mensaje": "Técnica incorrecta: detente y corrige antes de continuar para evitar una lesión.",
  "prob_incorrecta": 0.723,
  "umbrales": {"bajo": 0.58, "alto": 0.7},
  "ventanas": 3,
  "angulos_medios_grados": {"rodilla_izq": "...", "cadera_izq": "...", "cuello": "..."},
  "inclinacion_torso_grados": 26.3
}
```

> Los valores de ángulos están abreviados en el ejemplo. La probabilidad e inclinación son las de la demostración del notebook (`subject_001_squat_bad_diagonal`).

### Notas

- La app clasifica con el modelo ya entrenado; no entrena nada.
- La primera ejecución de YOLO sobre un video es la parte lenta (más sin GPU).
- Con el rendimiento actual (exactitud por video ≈ 0.64), el resultado es una **ayuda orientativa**: en la demostración, una sentadilla correcta también recibió aviso firme (falsa alarma).

## Estructura del notebook

| Fase | Contenido |
|---|---|
| 1 | Recolección y caracterización de datos |
| 2 | Extracción de pose, limpieza, características y ventanas |
| 3 | Comparación de técnicas (GRU clásica, por pares, con adversario, regresión logística, gradient boosting) |
| 4 | Entrenamiento y ablaciones |
| 5 | Evaluación fuera de muestra, umbrales, análisis de aciertos y errores |
| 6 | Interpretación, pipeline de inferencia (video → JSON → aviso) y app en Gradio |

## Tecnologías

Python · PyTorch · Ultralytics YOLO11-pose · scikit-learn · OpenCV · pandas · Gradio

## Autores

- Michel Burgos
- Juan David Daza

## Licencia

Código bajo licencia MIT (ajústala si prefieren otra). El dataset tiene su propia licencia en la fuente original.
