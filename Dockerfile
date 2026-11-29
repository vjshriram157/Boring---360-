FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    AI_TARGET_OUTPUT_WIDTH=2048 \
    AI_ENHANCE_TIMEOUT_SEC=260

RUN apt-get update && apt-get install -y --no-install-recommends \
    hugin-tools \
    enblend \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX_URL} \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user app.py ai_enhancer.py ./
COPY --chown=user:user templates ./templates
COPY --chown=user:user weights ./weights

RUN mkdir -p uploads outputs weights bin \
    && python -c "from pathlib import Path; from ai_enhancer import RealESRGANEnhancer; RealESRGANEnhancer(Path('/app')).ensure_weights()" \
    && chown -R user:user /app

USER user

EXPOSE 7860

# Single worker keeps in-memory STITCH_JOBS & RealESRGAN model shared across /stitch and /stitch/status/<job_id>
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 480 app:app"]
