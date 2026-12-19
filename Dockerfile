FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY --chown=user swa ./swa
COPY --chown=user static ./static
COPY --chown=user models ./models
USER user
# Downloads the 230 KB face detector if it is not already in models/ (fails the build loudly if it can't)
RUN python -m swa.fetch_yunet
ENV PORT=7860 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "-c", "uvicorn swa.app:app --host 0.0.0.0 --port ${PORT}"]
