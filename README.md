# Clasificación de animales con ResNet-50: CNN desde cero, Transfer Learning y Fine-Tuning

Proyecto final de Deep Learning. Se clasifican fotografías de **11 clases de animales** tomadas de ImageNet, entre ellas especies y razas muy parecidas (coyote, lobo rojo, lobo gris). Se comparan tres técnicas:

1. **CNN pequeña entrenada desde cero:** 1.9 M de parámetros.
2. **Transfer Learning:** ResNet-50 de ImageNet con todas sus capas congeladas y una cabeza nueva.
3. **Fine-Tuning:** ResNet-50 con la etapa `conv5` descongelada y lr = 1e-6, configuración elegida con validación entre 4 opciones.

## Resultados (conjunto de prueba, 683 imágenes)

| Modelo | Exactitud | Exactitud balanceada | F1 macro | Parámetros entrenables | Tiempo de entrenamiento |
|---|---|---|---|---|---|
| CNN desde cero | 60.3 % | 60.0 % | 57.2 % | 1 877 227 | 31.5 min |
| Transfer Learning | 95.7 % | 94.8 % | 94.6 % | 22 539 | 7.3 min |
| **Fine-Tuning** | **96.2 %** | **95.3 %** | **95.2 %** | 14 976 011 | 2.1 min (+10.6 min de búsqueda) |

Los tiempos se midieron en Kaggle con 2 GPU T4.

## Dataset

- **Nombre:** ImageNet15 Animals (unbalanced, aug2)
- **Fuente:** https://huggingface.co/datasets/CVdatasets/ImageNet15_animals_unbalanced_aug2
- **Descarga:** no hay que bajarlo a mano. Los notebooks lo descargan automáticamente con:

  ```python
  from datasets import load_dataset
  ds = load_dataset("CVdatasets/ImageNet15_animals_unbalanced_aug2")
  ```

**Limpieza aplicada** (en el notebook de limpieza y repetida al inicio del notebook final):

- Se eliminan 6 imágenes duplicadas que tenían etiquetas contradictorias.
- Se eliminan 3 clases con menos de 200 imágenes originales: White wolf, Greater Swiss Mountain dog y French bulldog.
- Se fusionan *Egyptian cat* y *Tiger cat* en una sola clase, `Domestic_cat`.
- Resultado: **4 596 imágenes en 11 clases**, divididas de forma estratificada en 70 / 15 / 15 (3 231 / 682 / 683).

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `notebooks/01_Limpieza_ImageNet15.ipynb` | Exploración y limpieza: nulos, duplicados (MD5 y hash perceptual), tamaños, clases. |
| `notebooks/02_Final_CNN_TL_FT.ipynb` | Notebook final ejecutado: preprocesamiento, las tres técnicas, curvas, evaluación y análisis. |
| `presentacion/Presentacion_final.pdf` | Presentación final. |
| `requirements.txt` | Dependencias para ejecutar los notebooks localmente. |
| `qr_repositorio.png` | Código QR a este repositorio. |

## Cómo reproducir los resultados

### Opción 1: Kaggle (la que se usó)

1. En Kaggle, *Create → New Notebook → File → Import Notebook* y sube `notebooks/02_Final_CNN_TL_FT.ipynb`.
2. En el panel derecho (*Settings*):
   - **Accelerator:** GPU T4 x2.
   - **Internet:** On, para descargar el dataset de Hugging Face. Kaggle pide verificar el teléfono para activarlo.
3. *Save Version → Save & Run All*. Tarda unos 60–75 min.
4. Al terminar, en la pestaña **Output** de esa versión están:
   - `resultados_final/`: tablas CSV, gráficas PNG y `resultados.json`.
   - `modelos/`: los tres modelos en formato `.keras`.

### Opción 2: Google Colab

1. Abre el notebook en Colab (*Archivo → Subir notebook*).
2. *Entorno de ejecución → Cambiar tipo de entorno → GPU T4*.
3. *Entorno de ejecución → Ejecutar todo*. Los modelos se guardan en Google Drive (`MyDrive/proyecto_dl_imagenet15`).

### Opción 3: local (con GPU NVIDIA)

```bash
git clone https://github.com/MarcosER816/Animal-Clasification.git
cd Animal-Clasification
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/02_Final_CNN_TL_FT.ipynb
```

Necesitas unos 4 GB de RAM libre para las imágenes preprocesadas. Sin GPU el notebook también corre, pero puede tardar varias horas.

## Configuración principal

**Entrada y división**

- **Imágenes:** 224 × 224 × 3, el tamaño de entrada de ResNet-50. Se recortan al centro conservando la proporción.
- **Semilla:** `42` para la división de datos y la inicialización de los modelos.

**Entrenamiento común**

- **Optimizador y batch:** Adam y batch de 32 en las tres técnicas.
- **Desbalance:** pesos por clase con `compute_class_weight('balanced')`.
- **Regularización:** aumento de datos solo en entrenamiento, EarlyStopping y ReduceLROnPlateau.

**Por técnica**

| Técnica | lr | Parada temprana | Regularización extra |
|---|---|---|---|
| CNN desde cero | 1e-3 | `val_accuracy`, paciencia 20 | Dropout 0.5, L2 = 1e-4 y aumento más fuerte |
| Transfer Learning | 1e-3 | `val_loss`, paciencia 6 | Dropout 0.3 |
| Fine-Tuning | 1e-6 | `val_loss`, paciencia 4 | Dropout 0.3; BatchNorm se mantiene congelada |

## Requisitos

- Python 3.10 o superior
- TensorFlow 2.15 o superior (probado con 2.21 en Kaggle)
- Las demás dependencias están en `requirements.txt`.
