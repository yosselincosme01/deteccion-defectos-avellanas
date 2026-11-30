<div align="center">

# 🔍 Inspección visual de defectos

**Método clásico paralelizado frente a aprendizaje profundo**

*Caso de estudio: avellanas del conjunto MVTec AD*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-scikit--image-5C3EE8?logo=opencv&logoColor=white)
![Paralelo](https://img.shields.io/badge/Paralelo-multiprocessing%20%7C%20CUDA-blueviolet)
![Dataset](https://img.shields.io/badge/Dataset-MVTec%20AD-orange)
![Licencia](https://img.shields.io/badge/Licencia-MIT-green)
![Estado](https://img.shields.io/badge/Estado-Completo-brightgreen)

*Proyecto final · Computación Paralela y Distribuida · Universidad Peruana Cayetano Heredia · 2026*

[📊 Presentación](presentacion/) · [📈 Resultados](resultados/) · [🖼️ Figuras](figuras/) · [📚 Datos](datos/README.md)

</div>

---

## 📌 Descripción

En la inspección industrial los defectos son **escasos, variados e impredecibles**: casi no hay ejemplos para entrenar un clasificador y siempre puede aparecer un defecto nuevo. Por eso el problema se plantea como **detección de anomalías**: el sistema aprende **solo de piezas sanas** y señala todo lo que se aleja de su patrón visual, indicando además **dónde** está el defecto mediante un mapa.

Este proyecto implementa y compara dos métodos de detección de anomalías, mide su costo computacional y cuánto se reduce con cómputo paralelo:

| | Método clásico | Método profundo |
|---|---|---|
| **Atributos** | Color (histograma HSV) + textura (GLCM) por zona | ResNet18 preentrenada con ImageNet (capas 2 y 3) |
| **Detector** | Modelo de mezcla gaussiana (GMM) | Vecino más cercano en un banco de memoria |
| **Base teórica** | Haralick et al. (1973), Böttger y Ulrich (2016), Sucar y Gómez (2004) | Roth et al. (2022), versión simplificada de PatchCore |
| **Paralelismo** | Secuencial frente a 2, 4 y 8 procesos (`multiprocessing`) | Hilos de PyTorch (16 en CPU) y GPU (CUDA) |

### 🌐 Una solución general, no solo para avellanas

**La arquitectura no depende del objeto inspeccionado.** Ninguna parte del código usa conocimiento específico de la avellana: ambos métodos solo necesitan imágenes de piezas sanas para el ajuste e imágenes de prueba con su etiqueta (y opcionalmente su máscara). Los atributos de color y textura, el GMM, la red preentrenada, el banco de memoria, la paralelización y las métricas se aplican igual a **cualquiera de las 15 categorías de MVTec AD** (texturas como alfombra o madera, y objetos como tornillos o botellas) o a otro conjunto con la misma organización de carpetas. Las imágenes se reducen a un tamaño fijo al leerlas, así que tampoco importa su resolución original.

La avellana (*hazelnut*) se eligió como **caso de estudio** porque es el caso más exigente para el método clásico:

- es la categoría con **más imágenes sanas** (391), lo que permite probar con solo el 10 %;
- combina defectos de **textura** (grietas, cortes, agujeros) y de **color** (impresiones);
- cada avellana tiene forma y vetas propias y aparece **rotada al azar**: en la evaluación original de MVTec AD los métodos clásicos ni siquiera pudieron aplicarse a esta categoría.

Ver [Usar otra categoría](#-usar-otra-categoría-u-otro-conjunto) para adaptar la solución.

## ❓ Pregunta de investigación e hipótesis

> ¿Qué método, clásico o profundo, detecta y localiza mejor los defectos cuando cambian la cantidad de datos y la resolución, a qué costo computacional, y cuánto se acelera el método clásico al paralelizarlo?

| | Hipótesis | Veredicto |
|---|---|---|
| **H1 · Datos** | Con pocos datos el clásico es competitivo; con datos suficientes, el profundo detecta mejor. | ❌ **Refutada en parte**: el profundo ganó con cualquier cantidad de datos (AUROC 1,000 frente a 0,916 con 39 imágenes). |
| **H2 · Escalabilidad** | La extracción escala casi linealmente; el total lo limita la parte secuencial (Amdahl). | ✅ **Confirmada con matices**: eficiencia de 91–99 % hasta 4 procesos; con 8 cae por los núcleos de eficiencia. |
| **H3 · Resolución** | Pasar de 256 a 512 px aumenta el costo sin mejorar la detección. | 🟡 **Confirmada en parte**: no mejora la detección y cuesta 2–3 veces más, pero sí mejora la localización. |

**Por qué falló H1:** suponía que el método profundo aprende sus atributos de los datos; el nuestro los toma de una red ya entrenada con más de un millón de imágenes, y las imágenes sanas solo llenan el banco de memoria.

## 🏗️ Arquitectura

Una etapa común de preparación, dos ramas de detección independientes y una etapa común de evaluación. Ambas ramas producen, para cada imagen de prueba, un **mapa de defectos** del tamaño de la imagen y un **puntaje de anomalía** (el máximo del mapa), por lo que se evalúan con exactamente las mismas métricas.

```mermaid
flowchart LR
    A["🖼️ Imágenes<br/>MVTec AD<br/>(cualquier categoría)"] --> B["✂️ Preparación<br/>256 / 512 px"]
    B --> C1["🎨 Color HSV + GLCM<br/>por zona"]
    C1 --> C2["📐 GMM<br/>(secuencial)"]
    B --> D1["🧠 ResNet18<br/>capas 2 y 3"]
    D1 --> D2["📏 Vecino más<br/>cercano"]
    C2 --> E["🗺️ Mapa de defectos<br/>y puntaje"]
    D2 --> E
    E --> F["📊 Evaluación<br/>calidad y costo"]
    C1 -.- P[["⚡ p procesos<br/>multiprocessing"]]
    D1 -.- G[["⚡ 16 hilos / GPU"]]
    D2 -.- G
```

**Rama clásica.** Cada imagen se divide en zonas de 32 × 32 px que se solapan a la mitad (225 zonas a 256 px, 961 a 512 px). Cada zona se describe con **34 atributos**: 24 de color (histograma de 8 barras por canal H, S y V) y 10 de textura (energía, entropía, correlación, inercia y homogeneidad de la GLCM a distancias 1 y 2, promediadas sobre 0°, 45°, 90° y 135°, lo que las hace independientes de la orientación). Con las zonas sanas se ajusta un GMM de 8 componentes; el puntaje de una zona es su log-verosimilitud negativa.

**Rama profunda.** Una ResNet18 preentrenada, sin reentrenar, describe cada posición con 384 valores (capas 2 y 3 concatenadas). Con las imágenes sanas se forma un banco de memoria de 50 000 vectores; el puntaje de cada posición es la distancia euclidiana a su vecino más cercano en el banco.

## ⚡ Estrategia paralela

En el método clásico secuencial, **el 85 % del tiempo es la extracción de atributos** (54 s de 64 s a 256 px), con costo O(N · Z): N = 501 imágenes y Z zonas por imagen. Cada imagen se procesa de forma independiente → **paralelismo de datos**.

| Aspecto | Decisión |
|---|---|
| **Herramienta** | `multiprocessing.Pool` sobre la extracción de atributos; el GMM queda secuencial (algoritmo iterativo sobre todos los datos). |
| **Procesos, no hilos** | El recorrido de zonas se ejecuta en Python y el GIL impide acelerarlo con hilos. Sin datos compartidos modificables → sin candados. |
| **Comunicación** | Hacia los trabajadores van solo **rutas de archivo**; de vuelta, los atributos (14,6 MiB a 256 px y 62,4 MiB a 512 px por ejecución). |
| **Balance de carga** | Lotes dinámicos de `max(1, N / 4p)` imágenes: unos cuatro lotes por trabajador. |
| **Sincronización** | `pool.map` espera a todos los lotes (barrera implícita) y conserva el orden. |
| **Medición honesta** | 1 hilo por proceso en las librerías numéricas y desactivación del modo de ahorro de energía de Windows (`src/comun/configuracion.py`). |

El **método profundo** no se paraleliza con procesos: PyTorch reparte la red y el cálculo de distancias entre los 16 hilos de la CPU o los ejecuta en la GPU. Su etapa más costosa es la búsqueda: 1024 posiciones × 50 000 vectores por imagen a 256 px.

**Verificación.** Cada ejecución paralela se comparó con la secuencial de la misma repetición: atributos de las 501 imágenes idénticos elemento a elemento (`numpy.array_equal`), puntajes idénticos y AUROC idéntico. Las **18 ejecuciones paralelas** (2 tamaños × 3 números de procesos × 3 repeticiones) superaron las tres comprobaciones. En GPU, el AUROC por imagen es idéntico y el AUROC por píxel coincide hasta la quinta cifra decimal.

## 🧪 Diseño experimental

| ID | Equipo | Qué se compara | Px | Rep. |
|:-:|:-:|---|:-:|:-:|
| E1 | A | Clásico secuencial | 256, 512 | 3 |
| E2 | A | Clásico con 2, 4 y 8 procesos | 256, 512 | 3 |
| E3 | A | Profundo en CPU (16 hilos) | 256 | 3 |
| E4 | A | Ambos con 10, 25, 50 y 100 % de las sanas (39 a 391) | 256 | 1 |
| E5 | A | Ambos a mayor resolución | 512 | 1 |
| E6 | B | Memoria pico e IoU de ambos | 256, 512 | 1 |
| E7 | B | Profundo en CPU y en GPU | 256, 512 | 3 |

**Métricas.** Aceleración S(p) = T(1) / T(p) y eficiencia E(p) = S(p) / p, imágenes por segundo, memoria pico; AUROC por imagen, por píxel y por tipo de defecto; precisión, recall, F1 e IoU.

**Equipos.** Cada comparación de tiempos se hizo completa dentro de un mismo equipo (no es un sistema distribuido: las dos computadoras no intercambian datos). Las mismas configuraciones dieron exactamente la misma calidad en ambos.

| | Equipo A | Equipo B |
|---|---|---|
| Procesador | Intel Core i7-13620H: 6 núcleos P + 4 E, 16 hilos | AMD Ryzen 7 7435HS: 8 núcleos, 16 hilos |
| Memoria | 32 GB | 24 GB |
| GPU | (no se usó) | NVIDIA RTX 4060 Laptop, 8 GB |
| PyTorch | 2.15.0 (CPU) | 2.11.0 con CUDA 12.8 |
| Experimentos | E1–E5 | E6 y E7 |

## 📊 Resultados principales

### 1. Aceleración del método clásico (E1 y E2, equipo A)

| Procesos | Speedup extracción 256 px | Speedup extracción 512 px | Speedup total 256 px | Speedup total 512 px |
|:-:|:-:|:-:|:-:|:-:|
| 2 | 1,98× (99 %) | 1,98× (99 %) | 1,73× | 1,87× |
| 4 | 3,63× (91 %) | 3,83× (96 %) | 2,63× | 3,26× |
| 8 | 4,72× (59 %) | 5,14× (64 %) | 3,07× | 4,08× |

*Mínimo de 3 repeticiones; entre paréntesis, la eficiencia de la extracción.*

- **Tiempo total con 8 procesos:** de 64 s a 21 s a 256 px y de 200 s a 49 s a 512 px.
- **Hasta 4 procesos la extracción escala casi linealmente.** Con 8 la eficiencia cae al 59–64 %: el procesador tiene solo 6 núcleos de rendimiento, y como `pool.map` espera a todos, el proceso que corre en un núcleo de eficiencia fija el tiempo final.

![Speedup y eficiencia](figuras/fig_speedup_eficiencia.png)

### 2. Ley de Amdahl: lo secuencial limita

El ajuste del GMM tarda lo mismo con cualquier número de procesos. Si f es la fracción secuencial, S(p) ≤ 1 / (f + (1 − f) / p).

| Resolución | f (GMM) | Teórico con 8 procesos | Medido | Techo (1/f) |
|:-:|:-:|:-:|:-:|:-:|
| 256 px | 15 % | 3,9× | 3,1× | 6,8× |
| 512 px | 6 % | 5,6× | 4,1× | 16× |

Más resolución significa más trabajo paralelo: f baja y la aceleración sube. **Paralelizar rinde más con problemas grandes.**

![Desglose de tiempos](figuras/fig_desglose_tiempos.png)

### 3. Detección y localización (E3, E4, E5 y E6)

| Métrica (256 px, 100 % de datos) | Clásico | Profundo |
|---|:-:|:-:|
| AUROC por imagen | 0,927 | **1,000** |
| AUROC por píxel | 0,957 | **0,987** |
| IoU global | 0,30 | **0,43** |
| AUROC grietas / cortes / agujeros / impresiones | 0,92 / 0,79 / 0,99 / 1,00 | 1,00 / 1,00 / 1,00 / 1,00 |
| Sanas marcadas como defectuosas | 10 de 40 | 0 de 40 |

- El clásico confunde los **cortes finos con las vetas de la cáscara**; nunca falla con agujeros ni impresiones.
- Como referencia, en la evaluación original de MVTec AD los autoencoders lograron un AUROC por píxel de 0,95–0,97 en la avellana: el clásico (0,957) queda a su altura y el profundo (0,987) los supera.
- **Pocos datos:** con solo 39 imágenes sanas el profundo mantiene AUROC 1,000 y el clásico obtiene 0,916.
- **512 px** no mejora la detección y cuesta 2,3 a 3 veces más tiempo, pero **sí localiza mejor**: IoU de 0,30 a 0,38 en el clásico y de 0,43 a 0,49 en el profundo.
- **Memoria:** el profundo usa entre 2,8 y 3,4 veces más que el clásico (1,9–2,6 GB frente a 0,7–0,8 GB).

![Mapas de defectos](figuras/fig_mapas_defectos.png)

![Pocos datos](figuras/fig_pocos_datos.png)

### 4. Método profundo en CPU frente a GPU (E7, equipo B)

| | 256 px | 512 px |
|---|:-:|:-:|
| Tiempo total CPU (16 hilos) | 35,4 s | 98,3 s |
| Tiempo total GPU (RTX 4060) | 15,9 s | 20,0 s |
| **Aceleración total** | **2,2×** | **4,9×** |
| Aceleración de la búsqueda | 8,4× | 12,2× |

- La transferencia CPU ↔ GPU es **menos del 1 %** del tiempo: solo viajan las imágenes reducidas y un mapa por imagen.
- **Nuevo cuello de botella:** leer y preparar las imágenes en la CPU, cerca del **80 % del tiempo en GPU**. Es el mismo límite de Amdahl, ahora con la lectura como etapa no paralelizada.

### 5. ¿Qué opción conviene?

| Opción (256 px) | AUROC | Tiempo | Memoria |
|---|:-:|:-:|:-:|
| Clásico, 1 proceso | 0,927 | 64 s | 0,7 GB |
| Clásico, 8 procesos | 0,927 | 21 s | 0,7 GB |
| Profundo en CPU | 1,000 | 30 s | 1,9 GB |
| Profundo en GPU | 1,000 | 2,2× menos que en CPU | 1,7 GB + 0,4 GB en GPU |

*Los tiempos en CPU se midieron en el mismo equipo; la GPU se compara con la CPU de su propio equipo.*

- **Para detectar mejor:** el método profundo, en GPU si está disponible.
- **Con poca memoria o si hay que explicar el resultado** (qué atributo, color o textura, hizo sospechosa una zona): el método clásico en paralelo.
- **La versión paralela del clásico conviene siempre que haya más de un núcleo:** con 4 procesos ya reduce el tiempo a menos de la mitad, sin cambiar el resultado ni aumentar la memoria.

Tablas completas: [`resultados/tabla_rendimiento.md`](resultados/tabla_rendimiento.md) y [`resultados/tabla_calidad.md`](resultados/tabla_calidad.md).

## ✅ Conclusiones

1. **El paralelismo funciona:** el clásico es hasta **4,1× más rápido** con 8 procesos (extracción hasta 5,1×), con resultados idénticos a la versión secuencial.
2. **El profundo detecta y localiza mejor**, incluso con pocos datos: AUROC por imagen de **1,000** desde 39 imágenes sanas.
3. **El clásico usa hasta 3,4× menos memoria** y es interpretable.
4. **El límite es lo secuencial:** el GMM en el método clásico y la lectura de imágenes en el profundo con GPU.

Las conclusiones sobre el paralelismo dependen de la estructura del algoritmo y no del objeto, por lo que se espera que se mantengan en otras categorías; las de calidad se obtuvieron en una sola categoría y deben comprobarse en otras.

## ⚠️ Limitaciones y trabajo futuro

| Limitación | Siguiente paso |
|---|---|
| Umbrales de F1 e IoU elegidos sobre la prueba: valores optimistas. | Elegir los umbrales con imágenes sanas de validación. |
| El profundo satura en AUROC 1,000 y no muestra diferencias. | Evaluar otras categorías: texturas como la alfombra y objetos difíciles como el tornillo. |
| Una categoría y una semilla; sin cambios de iluminación ni orientación. | Estudiar cambios de iluminación y orientación. |
| La parte secuencial limita: el GMM y la lectura de imágenes con GPU. | Paralelizar la lectura y solaparla con la GPU; reducir el costo del GMM. |
| Con 8 procesos entran los núcleos de eficiencia. | Medir con 6 procesos para confirmar su efecto. |

## 📁 Estructura del repositorio

```
deteccion-defectos-avellanas/
├── datos/                      # Dataset (no se sube; ver datos/README.md)
├── src/
│   ├── comun/
│   │   ├── configuracion.py    # 1 hilo por proceso y modo de energía (va primero)
│   │   ├── datos.py            # Lectura de imágenes, etiquetas y máscaras
│   │   ├── caracteristicas.py  # Atributos de color (HSV) y textura (GLCM) por zona
│   │   ├── modelo_clasico.py   # GMM, mapa de defectos y flujo compartido
│   │   └── metricas.py         # AUROC, precisión, recall, F1 e IoU
│   ├── secuencial/
│   │   └── clasico_secuencial.py   # Método clásico, 1 proceso (línea base)
│   ├── paralelo/
│   │   └── clasico_paralelo.py     # Método clásico, p procesos + verificación
│   └── profundo/
│       └── resnet_knn.py           # ResNet18 + vecino más cercano (CPU o GPU)
├── experimentos/
│   ├── rendimiento.py          # E1 y E2
│   ├── graficas_rendimiento.py
│   ├── calidad.py              # E3, E4 y E5
│   ├── graficas_calidad.py
│   └── memoria_iou.py          # E6 y E7 (memoria, IoU, CPU frente a GPU)
├── resultados/                 # CSV y tablas con los resultados
├── figuras/                    # Gráficas y mapas de defectos
└── presentacion/               # Diapositivas de la exposición (PDF)
```

## ⚙️ Instalación y uso

### Requisitos

- Python **3.12** (probado con 3.12.10 en Windows 11)
- Unos 2 GB libres (librerías + dataset)
- GPU NVIDIA **opcional** (solo para el método profundo en GPU)

### 1. Clonar e instalar

```powershell
git clone https://github.com/yosselincosme01/deteccion-defectos-avellanas.git
cd deteccion-defectos-avellanas
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> En Linux o macOS: `python3.12 -m venv .venv` y `source .venv/bin/activate`.
> Si Windows bloquea `pip.exe`, usar siempre `python -m pip`.
> Si PowerShell no deja activar el entorno: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Para usar la GPU hay que instalar PyTorch con CUDA **antes** que el resto de dependencias (ejemplo para CUDA 12.8):

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. Descargar el dataset

Seguir las instrucciones de [`datos/README.md`](datos/README.md). Al final debe existir `datos/hazelnut/train`, `datos/hazelnut/test` y `datos/hazelnut/ground_truth`.

Comprobar:

```powershell
python -m src.comun.datos
```

Salida esperada: `Entrenamiento: 391 sanas` y `Prueba: 110 imágenes (40 sanas, 70 con defecto)`.

### 3. Ejecutar cada versión

Todos los comandos se ejecutan desde la raíz del proyecto, con el entorno activado.

| Qué | Comando | Tiempo aprox.* |
|---|---|---|
| Clásico, secuencial | `python -m src.secuencial.clasico_secuencial` | ~65 s |
| Clásico, paralelo (4 procesos) | `python -m src.paralelo.clasico_paralelo --procesos 4` | ~25 s |
| Paralelo + verificar igualdad con la secuencial | `python -m src.paralelo.clasico_paralelo --procesos 4 --verificar` | ~90 s |
| Profundo en CPU (ResNet18) | `python -m src.profundo.resnet_knn` | ~30 s |
| Profundo en GPU | `python -m src.profundo.resnet_knn --dispositivo cuda` | ~16 s** |

Opciones comunes: `--tam 512` (resolución) y `--fraccion 0.25` (usar el 25 % de las imágenes sanas). La primera ejecución del método profundo descarga los pesos de ResNet18 (~45 MB).

*\*Equipo A: Intel Core i7-13620H, 32 GB de RAM. \*\*Equipo B: RTX 4060 Laptop.*

### 4. Repetir los experimentos

```powershell
python -m experimentos.rendimiento            # E1 y E2 (~35 min)
python -m experimentos.graficas_rendimiento
python -m experimentos.calidad                # E3, E4 y E5 (~10 min)
python -m experimentos.graficas_calidad
python -m experimentos.memoria_iou            # E6 y E7 (~20 min)
```

Para pruebas cortas, agregar `--rapido` a `rendimiento` o `calidad`. Para correr solo una parte de E6/E7: `--solo e6` o `--solo e7`. Sin GPU, E7 mide solo la CPU. E6 y E7 escriben solo sus propios archivos (`e6_*.csv`, `e7_*.csv`, `entorno_equipo_b.txt`), sin tocar los resultados de E1–E5.

**Condiciones de medición.** Los tiempos son muy sensibles a la carga de la máquina. Para resultados comparables:

- equipo conectado a la corriente y en modo de máximo rendimiento;
- cerrar navegadores, videollamadas, launchers de juegos, Docker y otros programas;
- no usar el equipo durante la medición.

Con programas abiertos, el mismo cálculo llegó a variar hasta 8 veces. Por eso se reportan 3 repeticiones y se usa el **mínimo** como estimación del costo real (las perturbaciones externas solo pueden aumentar el tiempo).

### 5. Dónde están los resultados

| Archivo | Contenido |
|---|---|
| `resultados/rendimiento.csv` | Cada ejecución de E1 y E2: tiempos por etapa, AUROC y verificación |
| `resultados/calidad.csv` | Cada ejecución de E3, E4 y E5: todas las métricas y tiempos |
| `resultados/tabla_rendimiento.md` | Resumen: mínimo, mediana, speedup y eficiencia |
| `resultados/tabla_calidad.md` | Resumen de calidad por método y condición |
| `resultados/entorno.txt` | Sistema y versiones de las librerías (equipo A) |
| `resultados/e6_memoria_iou.csv` | E6: memoria pico e IoU de cada método (equipo B) |
| `resultados/e7_cpu_gpu.csv` | E7: profundo en CPU y GPU, con transferencia separada (equipo B) |
| `resultados/entorno_equipo_b.txt` | Sistema, GPU y versiones del equipo B |
| `figuras/` | Speedup, eficiencia, desglose de tiempos, pocos datos y mapas |

Los mapas de defectos (`resultados/*.npz`, ~25 MB cada uno) no se suben; se regeneran al correr los experimentos.

## 🔄 Usar otra categoría u otro conjunto

Las 15 categorías de MVTec AD comparten la misma estructura de carpetas (`train/good`, `test/<defecto>`, `ground_truth/<defecto>`). Para usar otra:

1. Descargar la categoría (por ejemplo `carpet` o `screw`) y descomprimirla en `datos/`.
2. Cambiar la ruta `RUTA_DATOS` en [`src/comun/datos.py`](src/comun/datos.py).
3. Actualizar los nombres de los tipos de defecto usados para el AUROC por tipo en [`src/comun/metricas.py`](src/comun/metricas.py).
4. Si los defectos tienen otro tamaño, revisar los parámetros del método clásico (tamaño de zona y número de componentes del GMM).

El resto (atributos, GMM, red, banco de memoria, paralelización y métricas) no cambia.

## 📚 Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), categoría *hazelnut*: 391 imágenes sanas de entrenamiento y 110 de prueba (40 sanas y 70 con defectos: 18 grietas, 17 cortes, 18 agujeros y 17 impresiones), RGB de 1024 × 1024 px, con máscaras píxel a píxel. Licencia CC BY-NC-SA 4.0; no se incluye en este repositorio. Detalles en [`datos/README.md`](datos/README.md).

## 📊 Presentación

Las diapositivas de la exposición están en [`presentacion/`](presentacion/).

## 👩‍💻 Equipo

| Integrante | Responsabilidad |
|---|---|
| **Yosselin Lizeth Cosme Perez** | Rama clásica, versiones secuencial y paralela, experimentos de rendimiento (equipo A) |
| **Emmy Abigayl Lopez Cueva** | Rama profunda, métricas, experimentos de calidad, memoria, IoU y GPU (equipo B) |

**Docentes:** Wilfredo Evangelista Falcon y Emanuel Ortiz Ortiz.

## 📖 Referencias

- Amdahl, G. M. (1967). Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities. *AFIPS Spring Joint Computer Conference*, 483–485.
- Bergmann, P., Fauser, M., Sattlegger, D. y Steger, C. (2019). MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. *CVPR*, 9592–9600.
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D. y Steger, C. (2021). The MVTec Anomaly Detection Dataset. *International Journal of Computer Vision*, 129, 1038–1059.
- Böttger, T. y Ulrich, M. (2016). Real-time Texture Error Detection on Textured Surfaces with Compressed Sensing. *Pattern Recognition and Image Analysis*, 26(1), 88–94.
- Haralick, R. M., Shanmugam, K. y Dinstein, I. (1973). Textural Features for Image Classification. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-3(6), 610–621.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*, 770–778.
- Napoletano, P., Piccoli, F. y Schettini, R. (2018). Anomaly Detection in Nanofibrous Materials by CNN-Based Self-Similarity. *Sensors*, 18(1), 209.
- Pimentel, M. A. F., Clifton, D. A., Clifton, L. y Tarassenko, L. (2014). A Review of Novelty Detection. *Signal Processing*, 99, 215–249.
- Python Software Foundation (2024). *multiprocessing — Process-based parallelism*. https://docs.python.org/3/library/multiprocessing.html
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T. y Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. *CVPR*, 14318–14328.
- Sucar, L. E. y Gómez, G. (2004). *Visión Computacional*. INAOE.
