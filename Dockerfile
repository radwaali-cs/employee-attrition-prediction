FROM python:3.12-slim
RUN apt-get update && apt-get install -y libgomp1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python -m src.train
CMD ["uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
