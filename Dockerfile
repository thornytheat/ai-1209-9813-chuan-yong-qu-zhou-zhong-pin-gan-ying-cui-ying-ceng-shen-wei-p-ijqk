FROM python:3.11-slim

WORKDIR /app
COPY . /app

ENV PYTHONPATH=/app/src
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["python3", "-m", "crank_quench_depth.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
