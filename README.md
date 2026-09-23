# Identificacion automatica de las lenguas indígenas Maya Náhuatl y Zapoteco

Repositorio de presentación y registro de pruebas y prototipos del proyecto de LID para Maya, Náhuatl y Zapoteco

Contenido:

- Prototipo
  - Aplicación móvil preliminar

- Datos
  - Información relevante sobre los prototipos y experimentos con los modelos

- Modelos
  - Creación y experimentación de los modelos de clasificación

## Entrenamiento (Modelos/entrenamiento)

El script `Modelos/entrenamiento/entrenamiento.py` usa `torch-directml` para
acelerar con GPU AMD en Windows. Por eso vive en un ambiente virtual aislado
con versiones pinneadas de torch/torchvision.

### Crear el ambiente (una sola vez)

Según el Python instalado, se usó 3.11 (torch-directml soporta hasta 3.12):

```powershell
python -m venv Modelos\entrenamiento\.venv
Modelos\entrenamiento\.venv\Scripts\python.exe -m pip install -r Modelos\entrenamiento\requirements-entrenamiento.txt
```

> `torch-directml` fija `torch==2.4.1` y `torchvision==0.19.1`; no mezclar con
> otros entornos del proyecto.

### Ejecutar

```powershell
Modelos\entrenamiento\.venv\Scripts\python.exe Modelos\entrenamiento\entrenamiento.py
```

Requiere los splits generados por `creacion_dataset.py` (`Modelos/CNN1/train` y
`Modelos/CNN1/validation`). La GPU se detecta sola (`torch-directml` →
CUDA/ROCm → CPU). Los artefactos (`log.csv`, `MobileNetV2.pth`, `curvas_fase*.png`)
se guardan en `Modelos/`.
