# Práctica CNN — CIFAR-10 con MobileNetV2 y Fine-Tuning
**MP1 | RA2**

## Estructura

| Archivo | Descripción |
|---|---|
| `ejercicio1_cnn.py` | CNN desde cero en CIFAR-10 |
| `ejercicio2_transfer_learning.py` | Transfer Learning con MobileNetV2 (sin resize) |
| `ejercicio3_resize.py` | MobileNetV2 con imágenes redimensionadas a 128x128 |
| `ejercicio4_finetuning.py` | Fine-Tuning: desbloqueo de capas en MobileNetV2 |

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python ejercicio1_cnn.py
python ejercicio2_transfer_learning.py
python ejercicio3_resize.py
python ejercicio4_finetuning.py
```

## Google Colab
Añade al inicio de cada script:
```python
# Montar Drive para guardar modelos
from google.colab import drive
drive.mount('/content/drive')
```
