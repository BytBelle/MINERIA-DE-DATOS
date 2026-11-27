FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Verifica la integridad de los datos versionados y entrena el modelo dentro de la imagen
RUN python -m src.data_version verify && python -m src.train --data-version v3 && python -m src.analysis --data-version v3

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
