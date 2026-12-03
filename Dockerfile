FROM python:3.11.11-slim-bookworm

# Cambia a true si despliegas en una VM con >=2 GB RAM y quieres STT_PROVIDER=hybrid o local
ARG INSTALL_LOCAL_WHISPER=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data

# Dependencias del sistema: ffmpeg (audio YouTube), libopus0 (voz Discord), git (ext voice-recv)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libopus0 \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Usuario no-root para endurecer el contenedor
RUN groupadd --gid 1000 botgroup \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash botuser

WORKDIR /app

COPY requirements-cloud.txt requirements.txt ./
RUN pip install --upgrade pip \
    && if [ "$INSTALL_LOCAL_WHISPER" = "true" ]; then \
        pip install -r requirements.txt; \
    else \
        pip install -r requirements-cloud.txt; \
    fi

COPY --chown=botuser:botgroup bot.py config.py counter.py matcher.py transcriber.py tts.py voice_listener.py youtube_player.py triggers.json ./

RUN mkdir -p /app/data && chown -R botuser:botgroup /app/data

USER botuser

CMD ["python", "bot.py"]
