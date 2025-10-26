import onnxruntime as ort
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- 1. Cargar Modelo ONNX ---
# Esto se ejecuta solo una vez cuando el servidor inicia.
try:
    session = ort.InferenceSession("mi_modelo.onnx")
    # Obtener los nombres exactos de entrada/salida del modelo
    INPUT_NAME = session.get_inputs()[0].name
    OUTPUT_NAME = session.get_outputs()[0].name
    print(f"Modelo cargado. Entrada: '{INPUT_NAME}', Salida: '{OUTPUT_NAME}'")
except Exception as e:
    print(f"ERROR: No se pudo cargar 'mi_modelo.onnx'. {e}")
    session = None

# --- 2. Definir Estructura de Datos (API) ---
# ¡DEBES ADAPTAR ESTO!
# Define qué datos JSON recibirá tu endpoint.
class InputModel(BaseModel):
    # Ejemplo: si tu modelo espera un vector de 10 floats
    features: list[float]
    # Si fuera una imagen: image_base64: str

# ¡DEBES ADAPTAR ESTO!
# Define qué datos JSON devolverá tu endpoint.
class OutputModel(BaseModel):
    # Ejemplo: si tu modelo devuelve una clasificación de 2 clases
    prediction: list[float]

# --- 3. Crear la Aplicación FastAPI ---
app = FastAPI(title="Servidor de Inferencia ONNX")

# --- 4. Crear Endpoint de Predicción ---
@app.post("/predict", response_model=OutputModel)
async def predict(data: InputModel):
    """
    Recibe datos, ejecuta la inferencia y devuelve la predicción.
    """
    if session is None:
        raise HTTPException(status_code=500, detail="Modelo no está cargado.")

    try:
        # --- A. PRE-PROCESAMIENTO ---
        # ¡DEBES ADAPTAR ESTO!
        # Convierte los datos de la API (data.features) al formato
        # exacto (shape, dtype) que tu modelo ONNX espera.
        
        # Ejemplo: convertir lista [1, 2, 3] a un array NumPy
        # de shape [1, 10] y tipo float32
        input_array = np.array(data.features, dtype=np.float32).reshape(1, -1)
        
        # --- INFERENCIA ---
        # Ejecutar el modelo
        result = session.run(
            [OUTPUT_NAME],      # Lista de nombres de salidas a calcular
            {INPUT_NAME: input_array} # Diccionario de entradas
        )
        
        # --- POST-PROCESAMIENTO ---
        # ¡DEBES ADAPTAR ESTO!
        # Convierte la salida del modelo (un array NumPy) a un
        # formato JSON amigable (como una lista).
        
        # result[0] es el primer (y en este caso, único) array de salida
        prediction_list = result[0].flatten().tolist()
        
        return OutputModel(prediction=prediction_list)

    except Exception as e:
        # Captura errores de pre-procesamiento o inferencia
        raise HTTPException(status_code=400, detail=f"Error en la predicción: {e}")

# --- 5. Endpoint de Salud (Buena práctica) ---
@app.get("/health")
def health_check():
    """Verifica si el servidor está vivo y el modelo cargado."""
    return {"status": "ok", "modelo_cargado": session is not None}