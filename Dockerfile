# Serve the static frontend that ships with the committed real scan JSON.
FROM node:20-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE ./
COPY jitter ./jitter
COPY data ./data
RUN pip install --no-cache-dir .
COPY --from=frontend-build /app/frontend/dist /app/frontend/dist
EXPOSE 8080
CMD ["python3", "-m", "http.server", "8080", "--directory", "frontend/dist"]
