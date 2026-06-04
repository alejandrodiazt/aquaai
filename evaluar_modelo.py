# -----------------------------------------------------------------------------
# PROYECTO: AquaAI - Script de Evaluación de Modelo
# MÓDULO: 06 - Visión Artificial
# UNIDAD: 4 - Generación de Métricas de Calidad
#
# DESCRIPCIÓN:
# Este script carga el modelo CNN entrenado y el dataset de validación para
# realizar una evaluación cuantitativa completa. Genera y guarda:
# 1. Un reporte de clasificación (Precisión, Recall, F1-Score).
# 2. Una matriz de confusión visual.
# -----------------------------------------------------------------------------

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

# --- CONFIGURACIÓN ---
# Asegurarse de que estas rutas y nombres coincidan con tus archivos
MODEL_PATH = 'aqua_model_v3.keras'
DATASET_DIR = 'dataset' # La carpeta que contiene las subcarpetas de clases
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# --- 1. CARGAR EL MODELO Y LAS CLASES ---
print(f"Cargando modelo desde '{MODEL_PATH}'...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    # El orden de las clases debe coincidir con el del entrenamiento
    class_names = ['clara', 'tipo_a_organica', 'tipo_b_inorganica']
    print("Modelo cargado exitosamente.")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit()

# --- 2. CARGAR EL DATASET DE VALIDACIÓN ---
# Usaremos ImageDataGenerator para cargar solo el subconjunto de validación
# Es crucial usar los mismos parámetros que en el entrenamiento (excepto el aumento de datos)
print(f"Cargando dataset de validación desde '{DATASET_DIR}'...")
validation_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255.,
    validation_split=0.2 # Debe ser el mismo split que en el entrenamiento
)

validation_generator = validation_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation', # Especificamos que queremos solo los datos de validación
    shuffle=False # IMPORTANTE: No barajar los datos para la evaluación
)

if validation_generator.samples == 0:
    print("Error: No se encontraron imágenes en el set de validación.")
    print("Verifica la ruta del dataset y la estructura de carpetas.")
    exit()

print(f"Se encontraron {validation_generator.samples} imágenes de validación.")

# --- 3. REALIZAR PREDICCIONES SOBRE TODO EL SET DE VALIDACIÓN ---
print("Realizando predicciones sobre el conjunto de validación...")
# El método predict() devuelve las probabilidades para cada clase
predictions = model.predict(validation_generator, verbose=1)

# Convertir las probabilidades a la clase predicha (el índice con el valor más alto)
y_pred = np.argmax(predictions, axis=1)

# Obtener las etiquetas verdaderas del generador
y_true = validation_generator.classes

# --- 4. GENERAR Y GUARDAR EL REPORTE DE CLASIFICACIÓN ---
print("\n--- REPORTE DE CLASIFICACIÓN ---")
# Generar el reporte con Precisión, Recall, F1-Score para cada clase
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Guardar el reporte en un archivo de texto
with open("reporte_clasificacion.txt", "w") as f:
    f.write("REPORTE DE CLASIFICACIÓN - AquaAI\n")
    f.write("="*40 + "\n")
    f.write(report)
print("Reporte de clasificación guardado en 'reporte_clasificacion.txt'")

# --- 5. GENERAR Y GUARDAR LA MATRIZ DE CONFUSIÓN ---
print("\nGenerando matriz de confusión...")
# Calcular la matriz de confusión
cm = confusion_matrix(y_true, y_pred)

# Crear la visualización
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicción del modelo')
plt.ylabel('Etiqueta real')
plt.title('Matriz de confusión - AquaAI')

# Guardar la imagen de la matriz
plt.savefig('matriz_confusion.png')
print("Matriz de confusión guardada en 'matriz_confusion.png'")
plt.show()

print("\n¡Análisis de métricas completado!")