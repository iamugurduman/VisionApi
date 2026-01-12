
FROM python:3.9-slim

# Çalışma klasörünü ayarla
WORKDIR /app

# Gerekli sistem kütüphanelerini yükle (OpenCV için gerekli)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Kütüphane listesini kopyala ve yükle
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tüm kodları ve model dosyalarını içeri kopyala
COPY . .

# Uygulamayı başlat (Port 7001)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7001"]