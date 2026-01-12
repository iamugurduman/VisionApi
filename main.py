from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import uvicorn
import torch
import cv2
import numpy as np
import pickle
import io
from PIL import Image
from model import ObjectDetector  # Az önce yarattığımız model.py dosyasından sınıfı çekiyoruz!
import sys

# Ayarlar
DEVICE = "cpu" # Sunucuda CPU kullanacağız (Daha basit ve ucuz)
MODEL_PATH = "detector.pth"
LE_PATH = "le.pickle"

app = FastAPI(title="Vision Staj Projesi - Obje Tespiti API")

print("Model yükleniyor...")
# 1. Modeli Yükle
# 'model.py' dosyasındaki ObjectDetector sınıfı burada şart!
model = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
model.eval()

# 2. Etiketleri Yükle
le = pickle.loads(open(LE_PATH, "rb").read())
print("Model ve Etiketler hazır!")

def preprocess_image(image_bytes):
    # Byte verisini resme çevir
    image = Image.open(io.BytesIO(image_bytes))
    image = np.array(image)
    
    # Resim RGB değilse çevir (Bazı resimler RGBA veya Gri olabilir)
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Boyutlandır (Eğitimdeki gibi 224x224)
    image = cv2.resize(image, (224, 224))
    
    # (H, W, C) -> (C, H, W)
    image = image.transpose((2, 0, 1))
    
    # Tensor yap, batch boyutu ekle ve normalize et (0-255 arası -> 0-1 arası değil, float32 yeterli)
    image = torch.from_numpy(image).float() / 255.0
    image = image.unsqueeze(0)
    return image

@app.get("/")
def home():
    return {"message": "Vision API Calisiyor! /predict adresine POST istegi atabilirsiniz."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Resmi oku
    image_bytes = await file.read()
    image_tensor = preprocess_image(image_bytes)
    
    # 2. Tahmin yap
    with torch.no_grad():
        (bboxPreds, classLogits) = model(image_tensor)
        
        # Sınıfı bul
        probs = torch.nn.Softmax(dim=1)(classLogits)
        classID = probs.argmax().item()
        className = le.inverse_transform([classID])[0]
        confidence = probs[0][classID].item()
        
        # Kutuyu bul (0-1 arasındaydı)
        (startY, startX, endY, endX) = bboxPreds[0]
        
    # 3. Sonucu döndür (JSON formatında)
    return {
        "prediction": className,
        "confidence": float(confidence),
        "bbox": {
            "startX": float(startX),
            "startY": float(startY),
            "endX": float(endX),
            "endY": float(endY)
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7001)