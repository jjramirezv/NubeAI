# main.py
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import google.generativeai as genai
import os
from dotenv import load_dotenv
from PIL import Image
import io
from fastapi.middleware.cors import CORSMiddleware

# --- Modelo de IA (opcional para /predict_image) ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
import numpy as np

# ---- Arquitectura del clasificador (si usas /predict_image) ----
def crear_modelo(num_clases: int):
  IMG_SHAPE = (224, 224, 3)
  base_model = ResNet50(input_shape=IMG_SHAPE, include_top=False, weights='imagenet')
  base_model.trainable = False
  modelo = Sequential([
      Input(shape=IMG_SHAPE),
      base_model,
      GlobalAveragePooling2D(),
      Dense(256, activation='relu'),
      Dense(num_clases, activation='softmax')
  ])
  return modelo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_PATH = os.path.join(BASE_DIR, 'modelo', 'modelo_nubes_resnet50_v1.keras')
IMG_SIZE = (224, 224)
NOMBRES_CLASES = ['Cirriforme', 'Cielo claro', 'Cumulonimbus', 'Cumulo', 'Cumuliformes altas', 'Estratiforme', 'Estratocumulos']

try:
  modelo_clasificacion = crear_modelo(len(NOMBRES_CLASES))
  modelo_clasificacion.load_weights(MODELO_PATH)
except Exception as e:
  print("[WARN] No se cargó el modelo de nubes:", e)
  modelo_clasificacion = None

# ---- FastAPI ----
app = FastAPI(
  title="Clasificador de Nubes",
  description="API para clasificar nubes y responder preguntas educativas",
  version="1.1.0",
)

origins = [
    "https://nube-ai-frontend-git-main-jelibeths-projects.vercel.app",  # tu frontend en Vercel (producción)
    "http://localhost:3000",   # dev React
    "http://127.0.0.1:3000",   # dev alternativa
    "http://localhost:8080",   
    "http://nube-ai-frontend-pz0n22qfe-jelibeths-projects.vercel.app"
]
app.add_middleware(
  CORSMiddleware,
  allow_origins=origins,
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

# ---- Gemini ----
load_dotenv(os.path.join(BASE_DIR, ".env"))
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

class ChatRequest(BaseModel):
  message: str
  temperature: float | None = 0.3
  context: str | None = None

CLOUD_SYSTEM_PROMPT = """
Eres un asistente virtual de meteorología, especializado en la identificación y explicación de tipos de nubes.
Tu propósito es educativo. No eres meteorólogo ni das pronósticos del tiempo.
"""

CLOUD_FEW_SHOTS = [
  {"role": "user", "parts": ["Hola, ¿qué hace esta página?"]},
  {"role": "model", "parts": ["Es una herramienta educativa con IA para identificar tipos de nubes en imágenes. No es un pronóstico."]},
]

@app.get("/")
def root():
  return {"message": "API de Clasificación de Nubes operativa."}

@app.post("/assistant_text")
async def assistant_text(req: ChatRequest):
  if not req.message or not req.message.strip():
    return {"error": "El mensaje no puede estar vacío."}

  try:
    # Puedes inyectar el contexto en el prompt si lo necesitas
    system_prompt = CLOUD_SYSTEM_PROMPT
    if req.context:
      system_prompt += f"\nContexto del usuario: {req.context}\n"

    model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=system_prompt)
    chat = model.start_chat(history=CLOUD_FEW_SHOTS)
    response = chat.send_message(req.message, generation_config={"temperature": req.temperature or 0.3})

    texto = (response.text or "").strip()
    return {"response": texto}  # <-- Clave unificada
  except Exception as e:
    return {"error": f"Ocurrió un error con la API de Gemini: {str(e)}"}

@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...)):
  if not modelo_clasificacion:
    return {"error": "El modelo de clasificación de nubes no está disponible."}
  try:
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize(IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    y_pred = modelo_clasificacion.predict(x)
    idx = int(np.argmax(y_pred[0]))
    clase = NOMBRES_CLASES[idx]
    conf = float(y_pred[0][idx])

    return {"prediction": clase, "confidence": conf}
  except Exception as e:
    return {"error": f"Error interno al procesar la imagen: {e}"}
