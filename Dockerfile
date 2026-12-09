FROM python:3.12-slim

# Hugging Face Spaces runs containers as uid 1000 and expects port 7860.
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Bake the embedding model and the vector index into the image so cold starts are fast.
RUN python -m app.ingest

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
