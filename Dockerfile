FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/app/data

WORKDIR /app
COPY requirements.txt ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       fonts-dejavu-core texlive-xetex texlive-latex-extra \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --user-group app \
    && mkdir -p /app/data \
    && chown app:app /app/data

COPY --chown=app:app . .
USER app

CMD ["python", "bot.py"]
