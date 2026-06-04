# -----------------------------------------------------------------------------
# PROYECTO: AquaAI - Generador de Dataset Sintético
# MÓDULO: 06 - Visión Artificial
# UNIDAD: 3 - v5.2 (Soporte Multi-formato de Imagen)
#
# DESCRIPCIÓN:
# Versión final que genera imágenes de alta resolución y detecta
# automáticamente archivos .png, .jpg y .jpeg en las carpetas semilla.
# -----------------------------------------------------------------------------

import cv2
import numpy as np
import os
import random

# --- CONFIGURACIÓN ---
SEMILLA_DIR = "imagenes_semilla"
DATASET_DIR = "dataset"
IMAGENES_POR_CLASE = 250
IMG_SIZE = (512, 512)

def augment_image_final(image):
    """
    Aplica una secuencia de aumentos de datos controlados para mayor variabilidad.
    """
    augmented = image.copy()

    # 1. Rotaciones de 90, 180, 270 grados (aleatorio)
    rot_choice = random.choice([None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE])
    if rot_choice is not None:
        augmented = cv2.rotate(augmented, rot_choice)

    # 2. Flip horizontal aleatorio (50% de probabilidad)
    if random.random() > 0.5:
        augmented = cv2.flip(augmented, 1)

    # 3. Ajuste de brillo, contraste y saturación con mayor rango
    hsv = cv2.cvtColor(augmented, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    brightness_change = random.randint(-40, 40)
    v = cv2.add(v, brightness_change)
    v[v > 255] = 255
    v[v < 0] = 0

    saturation_change = random.uniform(0.7, 1.3)
    s = np.uint8(np.clip(s * saturation_change, 0, 255))

    final_hsv = cv2.merge((h, s, v))
    augmented = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    
    # 4. Desenfoque leve (30% de probabilidad)
    if random.random() < 0.3:
        augmented = cv2.GaussianBlur(augmented, (5, 5), 0)

    return augmented

def generar_dataset():
    """
    Función principal que orquesta la generación del dataset.
    """
    if os.path.exists(DATASET_DIR):
        print(f"ADVERTENCIA: El directorio '{DATASET_DIR}' ya existe. Se recomienda borrarlo para empezar de cero.")
    else:
        os.makedirs(DATASET_DIR)
        print(f"Directorio '{DATASET_DIR}' creado.")

    # --- MAPEO AUTOMÁTICO MULTI-FORMATO ---
    MAPEO_SEMILLAS = {}
    if not os.path.isdir(SEMILLA_DIR):
        print(f"ERROR: La carpeta principal de semillas '{SEMILLA_DIR}' no existe.")
        return

    # Lista de extensiones de imagen soportadas
    extensiones_soportadas = ('.png', '.jpg', '.jpeg')

    for clase_nombre in os.listdir(SEMILLA_DIR):
        clase_path = os.path.join(SEMILLA_DIR, clase_nombre)
        if os.path.isdir(clase_path):
            # Filtrar archivos por las extensiones soportadas
            archivos = [f for f in os.listdir(clase_path) if f.lower().endswith(extensiones_soportadas)]
            if archivos:
                MAPEO_SEMILLAS[clase_nombre] = archivos
            else:
                print(f"ADVERTENCIA: No se encontraron imágenes ({', '.join(extensiones_soportadas)}) en la carpeta semilla '{clase_path}'")
    
    if not MAPEO_SEMILLAS:
        print("ERROR: No se encontraron carpetas de clase con imágenes soportadas en el directorio de semillas.")
        return

    semillas_cargadas = {}
    for clase, nombres_archivos in MAPEO_SEMILLAS.items():
        semillas_cargadas[clase] = []
        for nombre in nombres_archivos:
            ruta = os.path.join(SEMILLA_DIR, clase, nombre)
            img = cv2.imread(ruta)
            if img is None:
                print(f"ADVERTENCIA: No se pudo leer la imagen semilla '{ruta}'. Se omitirá.")
                continue
            semillas_cargadas[clase].append(img)
        print(f"Cargadas {len(semillas_cargadas[clase])} imágenes semilla para la clase '{clase}'.")

    for clase, lista_semillas in semillas_cargadas.items():
        if not lista_semillas:
            print(f"Saltando la clase '{clase}' porque no se cargaron imágenes semilla válidas.")
            continue

        clase_path = os.path.join(DATASET_DIR, clase)
        if not os.path.exists(clase_path):
            os.makedirs(clase_path)
        
        print(f"\nGenerando {IMAGENES_POR_CLASE} imágenes para la clase '{clase}'...")
        
        count = 0
        while count < IMAGENES_POR_CLASE:
            semilla_original = random.choice(lista_semillas)
            
            h_orig, w_orig, _ = semilla_original.shape
            escala = max(IMG_SIZE[0] / h_orig, IMG_SIZE[1] / w_orig) * 1.5
            nuevo_w, nuevo_h = int(w_orig * escala), int(h_orig * escala)
            semilla_resized = cv2.resize(semilla_original, (nuevo_w, nuevo_h))

            h, w, _ = semilla_resized.shape
            x = random.randint(0, w - IMG_SIZE[1])
            y = random.randint(0, h - IMG_SIZE[0])
            crop = semilla_resized[y:y+IMG_SIZE[0], x:x+IMG_SIZE[1]]

            imagen_generada = augment_image_final(crop)

            # Guardar siempre como .png para mantener la calidad sin compresión con pérdida
            nombre_salida = f"{clase}_{count+1}.png"
            ruta_salida = os.path.join(clase_path, nombre_salida)
            cv2.imwrite(ruta_salida, imagen_generada)
            
            count += 1
            print(f"  -> Generada: {nombre_salida}", end='\r')

        print(f"\nClase '{clase}' completada.")

    print("\n¡Generación del dataset finalizada con éxito!")

if __name__ == "__main__":
    generar_dataset()