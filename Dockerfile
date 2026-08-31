# 1. Gunakan sistem dasar Python yang ringan
FROM python:3.10-slim

# 2. Buat folder kerja di dalam container
WORKDIR /app

# 3. Copy daftar library dan install di dalam container
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy folder aplikasi, logika model, dan model terlatih
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/

# 5. Buka port 8000 agar API bisa diakses dari luar
EXPOSE 8000

# 6. Perintah otomatis untuk menjalankan FastAPI saat container start
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]