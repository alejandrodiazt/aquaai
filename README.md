# AquaAI - Sistema de Soporte a la Decisión

Este repositorio contiene el módulo funcional de **Visión Artificial (Módulo 06)** para la plataforma **AquaAI**. El sistema integra una red neuronal convolucional (CNN) optimizada para el diagnóstico visual del tipo de agua con algoritmos de control físico-químico en tiempo real. Su objetivo es calcular con precisión matemática las dosis óptimas de coagulante y desinfectante en plantas de tratamiento de agua, minimizando el error humano y optimizando el uso de reactivos industriales.

## Características principales

*   **Diagnóstico automatizado por CNN**: Clasificación en tiempo real de tres estados críticos de turbidez del agua: `clara`, `tipo_a_organica` (alta carga orgánica) y `tipo_b_inorganica` (alta turbidez inorgánica).
*   **Modo video (simulación de telemetría)**: Captura de flujo de video en vivo mediante cámara, integrado con controladores interactivos (*trackbars*) de OpenCV para emular sensores de Turbidez (NTU) y Temperatura (°C).
*   **Modo imagen (validación estática)**: Interfaz de línea de comandos para seleccionar y evaluar imágenes preexistentes dentro de lotes de prueba controlados.
*   **Lógica de dosificación inteligente**: Fórmulas matemáticas ajustadas dinámicamente según la temperatura, el tipo de matriz coloidal identificada por la CNN y restricciones de seguridad industrial (límite operativo estricto de 95.0 ppm de coagulante).

## Arquitectura del proyecto

```text
├── aqua_model_v3.keras      # Modelo predictivo CNN entrenado (formato Keras nativo)
├── imagenes_prueba/         # Banco de imágenes estáticas para validación del sistema
├── main.py                  # Script principal ejecutable (Prototipo Funcional Final)
├── .gitignore               # Exclusiones de Git (archivos pesados y temporales)
└── README.md                # Documentación técnica del sistema
```
## Rendimiento del modelo predictivo

El modelo alojado en aqua_model_v3.keras fue evaluado con un conjunto de prueba independiente de 106 muestras, alcanzando una precisión global (Accuracy) del 98%. A continuación se detalla el reporte de clasificación:

ClasePrecisionRecallF1-ScoreSupport
Agua Clara 1.000.950.9822
Tipo A: Orgánica 1.000.970.9939
Tipo B: Inorgánica 0.961.000.9845
Métricas Globales 0.980.980.98106

## Requisitos del entorno
Python 3.10 o superior 

## Dependencias de software instaladas:
Bashpip install opencv-python numpy tensorflow

## Instrucciones de uso

Ejecutar el script principal desde la terminal de comandos: python main.py

Seleccionar la modalidad operativa en el menú interactivo:

*   Opción 1: Inicia la captura de cámara web y despliega la ventana gráfica de control de parámetros (NTU y Temperatura). Presiona la tecla q para cerrar la sesión.

*   Opción 2: Despliega la lista de imágenes del directorio imagenes_prueba. Selecciona el índice numérico correspondiente para procesar la imagen de forma estática y ajustar la dosificación mediante los controladores gráficos. Presiona q para regresar al menú.
