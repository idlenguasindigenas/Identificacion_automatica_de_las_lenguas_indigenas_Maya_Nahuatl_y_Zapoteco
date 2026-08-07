import os
import io
import sys
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa.display
from PIL import Image
from tensorflow.keras.preprocessing import image

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.utils import resample
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "CNN1.keras")
TEST_DATA_DIR = os.path.join(BASE_DIR, "..", "Audios_Usar5s v2")
PRUEBA_MANUAL_DIR = os.path.join(BASE_DIR, "..", "prueba manual")
CSV_PATH = os.path.join(PRUEBA_MANUAL_DIR, "registro_prueba.csv")

CARPETAS_PRUEBA = [
    "Maya Test final recortados",
    "Nahuatl Test final recortados",
    "Zapoteco Test final recortados",
]

ETIQUETAS = {0: "Maya", 1: "Nahuatl", 2: "Zapoteco"}
INDICE_ETIQUETA = {"Maya": 0, "Nahuatl": 1, "Zapoteco": 2}
SR = 16000
IMG_SIZE = (224, 224)


VAD_THRESHOLD = 0.15
RMS_THRESHOLD = 0.005


def es_valido(wav_path: str) -> bool:
    """Check if audio passes VAD and RMS filtering (same thresholds as clean_dataset.py)."""
    try:
        y, _ = librosa.load(wav_path, sr=SR)
        if len(y) == 0:
            return False
        intervals = librosa.effects.split(y, top_db=30)
        voiced = sum(end - start for start, end in intervals)
        vad_ratio = voiced / len(y)
        rms = float(np.sqrt(np.mean(y ** 2)))
        return vad_ratio >= VAD_THRESHOLD and rms >= RMS_THRESHOLD
    except Exception:
        return False


def espectrograma_a_array(wav_path, target_size=IMG_SIZE):
    y, _ = librosa.load(wav_path, sr=SR)
    ms = librosa.feature.melspectrogram(y=y, sr=SR)
    log_ms = librosa.power_to_db(ms, ref=np.max)

    fig = plt.figure()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax = fig.add_subplot(1, 1, 1)
    librosa.display.specshow(log_ms, sr=SR)

    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)

    pil_img = Image.open(buf).convert('RGB').resize(target_size, Image.NEAREST)
    return image.img_to_array(pil_img)


def cargar_y_preparar(ruta):
    ext = os.path.splitext(ruta)[1].lower()
    if ext == '.wav':
        img_array = espectrograma_a_array(ruta)
    elif ext == '.png':
        img = image.load_img(ruta, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
    else:
        raise ValueError(f"Formato no soportado: {ext}. Usa .wav o .png")
    return np.expand_dims(img_array, axis=0) / 255.0


def extraer_lengua(nombre_carpeta):
    for lang in ["Maya", "Nahuatl", "Zapoteco"]:
        if nombre_carpeta.startswith(lang):
            return lang
    raise ValueError(f"No se pudo extraer la lengua de: {nombre_carpeta}")


def graficar_matriz(cm, etiquetas, output_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=etiquetas, yticklabels=etiquetas)
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.title('Matriz de Confusión - MobileNetV2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Matriz guardada en: {output_path}")


def balancear_clases(y_true, y_pred):
    clases, counts = np.unique(y_true, return_counts=True)
    min_count = counts.min()

    y_true_bal, y_pred_bal = [], []
    for cls in clases:
        mask = y_true == cls
        cls_true = y_true[mask]
        cls_pred = y_pred[mask]
        if len(cls_true) > min_count:
            cls_true, cls_pred = resample(
                cls_true, cls_pred,
                n_samples=min_count,
                random_state=42,
                replace=False
            )
        y_true_bal.extend(cls_true)
        y_pred_bal.extend(cls_pred)

    return np.array(y_true_bal), np.array(y_pred_bal)


def mostrar_detalle_errores(resultados, etiquetas):
    print("\n" + "-" * 60)
    print("ERRORES POR ARCHIVO (confianza > 10% en clase incorrecta):")
    print("-" * 60)
    errores = [r for r in resultados if r["real"] != r["pred"]]
    if not errores:
        print("  ¡No hubo errores!")
        return
    errores.sort(key=lambda r: r["confianza"], reverse=True)
    for r in errores[:20]:
        probs = " | ".join(
            f"{etiquetas[i]}: {r['probs'][i]*100:.1f}%"
            for i in sorted(etiquetas)
        )
        print(f"  {r['archivo']:40s} Real:{etiquetas[r['real']]:>8s}  Pred:{etiquetas[r['pred']]:>8s} ({r['confianza']:.1f}%)")
        print(f"  {'':40s} {probs}")
        print()


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No se encontró el modelo en: {MODEL_PATH}\n"
            "Ejecuta primero el notebook para generar el modelo .keras"
        )

    if not os.path.exists(TEST_DATA_DIR):
        raise FileNotFoundError(
            f"No se encontró el directorio: {TEST_DATA_DIR}\n"
            "Verifica que 'Audios_Usar5s v2' esté en la raíz del proyecto."
        )

    print("Cargando modelo MobileNetV2...")
    model = tf.keras.models.load_model(MODEL_PATH)

    y_true = []
    y_pred = []
    resultados = []
    archivos_procesados = 0
    archivos_saltados = 0
    total_archivos = 0
    conteo_original = {}
    contadores = {lang: 0 for lang in ["Maya", "Nahuatl", "Zapoteco"]}
    filas_csv = []

    for carpeta in CARPETAS_PRUEBA:
        dir_path = os.path.join(TEST_DATA_DIR, carpeta)
        if not os.path.isdir(dir_path):
            print(f"  [ADVERTENCIA] Carpeta no encontrada: {dir_path}")
            continue

        lengua_real = extraer_lengua(carpeta)
        label_true = INDICE_ETIQUETA[lengua_real]

        wavs = [f for f in os.listdir(dir_path) if f.lower().endswith('.wav')]
        total_archivos += len(wavs)
        conteo_original[lengua_real] = len(wavs)
        print(f"\nProcesando {carpeta}/ ({len(wavs)} archivos)...")

        for fname in wavs:
            wav_path = os.path.join(dir_path, fname)

            # Saltar archivos con mucho silencio/ruido
            if not es_valido(wav_path):
                print(f"  [SALTADO] {fname} (no pasa filtro de calidad)")
                archivos_saltados += 1
                continue

            try:
                img_listo = cargar_y_preparar(wav_path)
                predictions = model.predict(img_listo, verbose=0)[0]
                label_pred = np.argmax(predictions)
                confianza = predictions[label_pred] * 100

                lengua_predicha = ETIQUETAS[label_pred]
                contadores[lengua_predicha] += 1
                nombre_unico = f"{lengua_predicha}_{contadores[lengua_predicha]:04d}.wav"
                carpeta_destino = os.path.join(PRUEBA_MANUAL_DIR, lengua_predicha)
                os.makedirs(carpeta_destino, exist_ok=True)
                shutil.copy2(wav_path, os.path.join(carpeta_destino, nombre_unico))

                correcto = label_pred == label_true
                filas_csv.append({
                    "nombre": nombre_unico,
                    "idioma_original": lengua_real,
                    "Maya_%": round(float(predictions[0]) * 100, 2),
                    "Nahuatl_%": round(float(predictions[1]) * 100, 2),
                    "Zapoteco_%": round(float(predictions[2]) * 100, 2),
                    "resultado": "Correcta" if correcto else "Fallo",
                })

                y_true.append(label_true)
                y_pred.append(label_pred)
                resultados.append({
                    "archivo": fname,
                    "real": label_true,
                    "pred": label_pred,
                    "confianza": confianza,
                    "probs": predictions,
                })
                archivos_procesados += 1
            except Exception as e:
                print(f"  [ERROR] {fname}: {e}")

    print("\n" + "=" * 60)
    print(f"Archivos procesados: {archivos_procesados} / {total_archivos}")
    print(f"Archivos saltados por calidad: {archivos_saltados}")
    print("=" * 60)

    if filas_csv:
        df = pd.DataFrame(filas_csv, columns=[
            "nombre", "idioma_original", "Maya_%", "Nahuatl_%", "Zapoteco_%", "resultado"
        ])
        df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
        print(f"\nAudios guardados en 'prueba manual' por idioma predicho:")
        for lang in contadores:
            print(f"  {lang}: {contadores[lang]} archivo(s)")
        print(f"Registro guardado en: {CSV_PATH} ({len(filas_csv)} registros)")

    if archivos_procesados == 0:
        print("No se procesó ningún archivo. Saliendo.")
        return

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    clases, counts = np.unique(y_true, return_counts=True)
    min_count = counts.min()

    print(f"\nDistribución original:")
    for i in clases:
        print(f"  {ETIQUETAS[i]:>8s}: {conteo_original.get(ETIQUETAS[i], 0)} muestras")
    print(conteo_original)
    print(f"\nBalanceando a {min_count} muestras por clase...")

    y_true_bal, y_pred_bal = balancear_clases(y_true, y_pred)

    etiquetas_list = [ETIQUETAS[i] for i in sorted(ETIQUETAS)]

    print("\n" + "=" * 60)
    print("RESULTADOS ORIGINALES (sin balancear)")
    print("=" * 60)
    accuracy_raw = accuracy_score(y_true, y_pred)
    print(f"Precisión global: {accuracy_raw:.4f} ({accuracy_raw*100:.2f}%)")
    cm_raw = confusion_matrix(y_true, y_pred)
    print("\nMatriz de Confusión (original):")
    header = f"{'':>12s}" + "".join(f"{name:>10s}" for name in etiquetas_list)
    print(header)
    for i, name in enumerate(etiquetas_list):
        row = f"{name:>12s}" + "".join(f"{cm_raw[i, j]:>10d}" for j in range(len(etiquetas_list)))
        print(row)

    print("\n" + "=" * 60)
    print("RESULTADOS BALANCEADOS")
    print("=" * 60)
    accuracy_bal = accuracy_score(y_true_bal, y_pred_bal)
    print(f"Precisión global: {accuracy_bal:.4f} ({accuracy_bal*100:.2f}%)")

    print("\nReporte de clasificación (balanceado):")
    print(classification_report(y_true_bal, y_pred_bal, target_names=etiquetas_list, digits=4))

    cm_bal = confusion_matrix(y_true_bal, y_pred_bal)
    print("\nMatriz de Confusión (balanceada):")
    header = f"{'':>12s}" + "".join(f"{name:>10s}" for name in etiquetas_list)
    print(header)
    for i, name in enumerate(etiquetas_list):
        row = f"{name:>12s}" + "".join(f"{cm_bal[i, j]:>10d}" for j in range(len(etiquetas_list)))
        print(row)

    cm_path = os.path.join(BASE_DIR, "..", "revision 2 confusion_matrix.png")
    graficar_matriz(cm_bal, etiquetas_list, cm_path)

    mostrar_detalle_errores(resultados, ETIQUETAS)

    # Distribución de predicciones (para detectar sesgo)
    print("\n" + "=" * 60)
    print("DISTRIBUCIÓN DE PREDICCIONES")
    print("=" * 60)
    pred_counts = np.bincount(y_pred, minlength=len(ETIQUETAS))
    true_counts = np.bincount(y_true, minlength=len(ETIQUETAS))
    print(f"{'Clase':>12s}  {'Real':>6s}  {'Pred':>6s}  {'Dif':>6s}")
    for i in sorted(ETIQUETAS):
        diff = pred_counts[i] - true_counts[i]
        signo = "+" if diff > 0 else ""
        print(f"{ETIQUETAS[i]:>12s}  {true_counts[i]:>6d}  {pred_counts[i]:>6d}  {signo}{diff:>+5d}")
    diag = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    print(f"\nAciertos diagonales: {diag}/{len(y_true)} ({diag/len(y_true)*100:.1f}%)")


if __name__ == "__main__":
    main()
