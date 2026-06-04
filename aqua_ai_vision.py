# -----------------------------------------------------------------------------
# PROYECTO: AquaAI - Sistema de Soporte a la Decisión
# MÓDULO: 06 - Visión Artificial
# UNIDAD: 3 - Prototipo Funcional Final (EP-3)
#
# DESCRIPCIÓN:
# Versión final que integra el modelo CNN para el diagnóstico visual y
# los controladores interactivos para simular condiciones operativas (NTU, Temp),
# generando un boletín completo con recomendaciones de dosificación.
# -----------------------------------------------------------------------------

import cv2
import numpy as np
import tensorflow as tf
import os

# --- Cargar el modelo entrenado y definir clases ---
try:
    model = tf.keras.models.load_model('aqua_model_v3.keras')
    class_names = ['clara', 'tipo_a_organica', 'tipo_b_inorganica'] 
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    print("Asegúrate de que el archivo 'aqua_model_v3.keras' está en la misma carpeta.")
    exit()

def empty(a):
    pass

def generar_boletin_operativo(frame, turbidez_ntu, temperatura_c):
    """
    Recibe un frame y condiciones operativas, lo clasifica con la CNN
    y dibuja el boletín de soporte a la decisión.
    """
    if frame is None:
        return None

    # --- Preprocesamiento de la imagen para el modelo ---
    img_resized = cv2.resize(frame, (224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # --- Predicción con el modelo CNN ---
    predictions = model.predict(img_array, verbose=0)
    predicted_class_index = np.argmax(predictions)
    predicted_class = class_names[predicted_class_index]
    confidence = np.max(predictions)

    # --- Lógica de Dosificación Avanzada y Ajustada ---
    diagnostico = "Indeterminado"
    regimen = "Esperando clasificacion..."
    color_texto = (255, 255, 255)
    
    dosis_cloro_base = 1.5
    dosis_cloro = dosis_cloro_base + (turbidez_ntu / 100000.0)

    if confidence > 0.75:
        if predicted_class == 'tipo_a_organica':
            diagnostico = "Tipo A: Alta carga Organica"
            regimen = "Prueba de Jarros: CERRADA (Precision requerida)"
            color_texto = (0, 255, 255)
            dosis_cloro *= 1.7
            # Fórmula ajustada para que el máximo sea ~95 ppm
            dosis_base = 20.0 + (turbidez_ntu * 0.0045) 
            factor_temp = 1 + (15 - temperatura_c) * 0.007
            dosis_coagulante = (dosis_base * factor_temp)
            
        elif predicted_class == 'tipo_b_inorganica':
            diagnostico = "Tipo B: Alta turbidez Inorganica"
            regimen = "Prueba de Jarros: ABIERTA (Margen amplio)"
            color_texto = (0, 165, 255)
            dosis_base = 5.0 + (turbidez_ntu * 0.005)
            factor_temp = 1 + (15 - temperatura_c) * 0.007
            dosis_coagulante = dosis_base * factor_temp
            
        elif predicted_class == 'clara':
            diagnostico = "Agua Clara"
            regimen = "Prueba de Jarros: No necesaria" 
            color_texto = (255, 255, 0)
            if turbidez_ntu == 0:
                dosis_coagulante = 0.5
            else:
                dosis_coagulante = 2.0
    else:
        diagnostico = "Clasificacion incierta"
        regimen = "Se recomienda verificacion manual"
        dosis_coagulante = 2.0

    # Asegurar que la dosis no exceda el máximo de 95 ppm
    dosis_coagulante = min(dosis_coagulante, 95.0)

    # --- Creación del Boletín en la pantalla ---
    font_scale = min(frame.shape[1] / 1000, 1.0)
    cv2.rectangle(frame, (0, 0), (int(frame.shape[1]), 220), (0, 0, 0), -1)
    cv2.putText(frame, "--- BOLETIN OPERATIVO PROACTIVO (AquaAI) ---", (40, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"Diagnostico: {diagnostico} ({confidence*100:.1f}%)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, color_texto, 2)
    cv2.putText(frame, f"Regimen: {regimen}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, color_texto, 2)
    cv2.putText(frame, f"DOSIS DE COAGULANTE ({turbidez_ntu} NTU, {temperatura_c} C): {dosis_coagulante:.1f} ppm", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f"DOSIS DE DESINFECTANTE (Cloro): {dosis_cloro:.1f} ppm", (10, 185), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (0, 255, 0), 2)
    
    return frame

def modo_video():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se puede acceder a la camara.")
        return

    cv2.namedWindow("Controles")
    cv2.resizeWindow("Controles", 640, 120)
    cv2.createTrackbar("NTU", "Controles", 50, 15000, empty)
    cv2.createTrackbar("T(C)", "Controles", 15, 40, empty)

    print("\nIniciando modo VIDEO. Presiona 'q' en la ventana de la camara para salir.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        turbidez_actual = cv2.getTrackbarPos("NTU", "Controles")
        temperatura_actual = cv2.getTrackbarPos("T(C)", "Controles")
        
        frame_resultado = generar_boletin_operativo(frame, turbidez_actual, temperatura_actual)
        cv2.imshow('AquaAI - Sistema de soporte a la decision', frame_resultado)

        if cv2.waitKey(1) & 0xFF == ord('q'): break
    
    cap.release()
    cv2.destroyAllWindows()

def modo_imagen():
    ruta_carpeta = 'imagenes_prueba'
    if not os.path.exists(ruta_carpeta):
        print(f"Error: La carpeta '{ruta_carpeta}' no existe.")
        return

    imagenes = [f for f in os.listdir(ruta_carpeta) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not imagenes:
        print(f"No se encontraron imagenes en la carpeta '{ruta_carpeta}'.")
        return

    print("\n--- Selecciona una imagen de prueba ---")
    for i, nombre in enumerate(imagenes):
        print(f"  {i+1}: {nombre}")
    
    try:
        seleccion = int(input("Introduce el numero de la imagen que quieres analizar: ")) - 1
        if 0 <= seleccion < len(imagenes):
            ruta_completa = os.path.join(ruta_carpeta, imagenes[seleccion])
            frame = cv2.imread(ruta_completa)
            
            if frame is None:
                print(f"\nError: OpenCV no pudo cargar la imagen '{ruta_completa}'.")
                return

            cv2.namedWindow("Controles")
            cv2.resizeWindow("Controles", 640, 120)
            cv2.createTrackbar("NTU", "Controles", 50, 15000, empty)
            cv2.createTrackbar("T(C)", "Controles", 15, 40, empty)

            print(f"Analizando '{imagenes[seleccion]}'. Ajusta los controles y presiona 'q' para salir.")
            
            while True:
                turbidez_actual = cv2.getTrackbarPos("NTU", "Controles")
                temperatura_actual = cv2.getTrackbarPos("T(C)", "Controles")
                
                frame_copia = frame.copy()
                
                frame_resultado = generar_boletin_operativo(frame_copia, turbidez_actual, temperatura_actual)
                cv2.imshow('AquaAI - Sistema de soporte a la decision', frame_resultado)

                if cv2.waitKey(1) & 0xFF == ord('q'): break
            
            cv2.destroyAllWindows()
        else:
            print("Seleccion invalida.")
    except ValueError:
        print("Entrada invalida. Debes introducir un numero.")

# --- MENÚ PRINCIPAL ---
if __name__ == "__main__":
    while True:
        print("\n--- MENU PRINCIPAL AquaAI ---")
        print("1. Analizar desde la camara (Modo video)")
        print("2. Analizar una imagen (Modo imagen)")
        print("q. Salir")
        
        choice = input("Selecciona una opcion: ").lower()
        
        if choice == '1':
            modo_video()
        elif choice == '2':
            modo_imagen()
        elif choice == 'q':
            print("Saliendo del programa...")
            break
        else:
            print("Opcion no valida. Intentar de nuevo.")