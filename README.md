# Identificacion automatica de las lenguas indigenas Maya Nahuatl y Zapoteco

Repositorio de presentacion y registro de pruebas y prototipos del proyecto de LID para Maya, Nahuatl y Zapoteco.

## Contenido

- `prototipos/`: aplicacion movil preliminar (HablaIA).
- `Modelos/`: creacion y experimentacion de los modelos de clasificacion.

## Estructura de `Modelos/`

- `configuraciones.py`: rutas y parametros compartidos (fuente de verdad).
- `audios/`: audio fuente/recortado (`Audios v4/audios` y `Audios v4/Audios recortados`).
- `trozado/trozado.py`: recorta audios en clips de 5 s.
- `graficacion/graficacion.py`: genera espectrogramas y la particion balanceada.
- `particiones/CNN1/`: particion activa (`train/`, `validation/`, `test/`, `metadata.json`).
- `entrenamiento/`: scripts de entrenamiento (`entrenamiento_mobilenetv2.py`, `entrenamiento_mobilenetv3.py`, `entrenamiento_resnet18.py`).
- `inferencia/`: inferencia.
- `resultados/`: `graficos/`, `modelos finales/`, `log.csv`.
- `miscelaneo/`: utilidades (`audio_quality.csv`, etc.).

## Flujo de datos

1. `python Modelos/trozado/trozado.py` -> clips en `Modelos/audios/Audios v4/Audios recortados/`.
2. `python Modelos/graficacion/graficacion.py` -> espectrogramas/splits en `Modelos/particiones/CNN1/`.
3. Entrenar un modelo (ver abajo) -> modelo/curvas/matriz en `Modelos/resultados/` y registro en `Modelos/resultados/log.csv`.

## Entrenamiento

Los scripts usan `torch-directml` para acelerar con GPU AMD en Windows, en un ambiente virtual aislado con versiones pinneadas.

### Crear el ambiente (una sola vez)

```powershell
python -m venv Modelos\entrenamiento\.venv
Modelos\entrenamiento\.venv\Scripts\python.exe -m pip install -r Modelos\entrenamiento\requirements-entrenamiento.txt
```

> `torch-directml` fija `torch==2.4.1` y `torchvision==0.19.1`; no mezclar con otros entornos del proyecto.

### Ejecutar

```powershell
Modelos\entrenamiento\.venv\Scripts\python.exe Modelos\entrenamiento\entrenamiento_mobilenetv2.py
Modelos\entrenamiento\.venv\Scripts\python.exe Modelos\entrenamiento\entrenamiento_mobilenetv3.py
Modelos\entrenamiento\.venv\Scripts\python.exe Modelos\entrenamiento\entrenamiento_resnet18.py
```

Requiere los splits generados por `graficacion.py` (`Modelos/particiones/CNN1/train`, `validation`, `test`). La GPU se detecta sola (`torch-directml` -> CUDA/ROCm -> CPU).