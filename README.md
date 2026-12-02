# Bot de Discord — Música de YouTube + Control por Voz ("El pichula")

Bot de Discord en Python (`discord.py` + `discord-ext-voice-recv` + `davey`) compatible con el cifrado **DAVE E2EE** obligatorio de Discord:

- **Escucha en vivo el canal de voz** y detecta pedidos hablados como **`"El pichula, pone <canción o video>"`** (también `pon`, `poneme`, `ponete`, `reproduce`, `busca`, `toca`, `play`) y controles por voz (`salta`, `para`, `pausa`, `sigue`).
- **Modo de voz híbrido (`hybrid`)**: filtra toda la conversación localmente con `faster-whisper` (gratis, privado y sin límites) y **solo** envía a Groq (`whisper-large-v3-turbo`) los clips donde alguien pidió una canción, logrando máxima precisión en español e inglés.
- **Reproducción rápida desde YouTube**: streaming directo (`PLAYBACK_MODE=stream`, ~1.5 s) o descarga/conversión a `.mp3` con caché (`PLAYBACK_MODE=mp3`).
- **Comandos de texto y slash (`/`)**: `/join`, `/play`, `/skip`, `/stop`, `/pause`, `/resume`, `/queue`, `/volume`, `/count`, `/ayuda` (más atajos `!p`, `!pon`, `!pone`, `!musica`, `!yt`).
- **Contador persistente `!count`**: cuenta cuántas veces cada usuario dice `"pichula"` por texto o por voz (guardado en `counts.json`) y envía un aviso automático al superar las 100 veces.
- **Seguridad endurecida**: whitelist estricta de dominios de YouTube (anti-SSRF), `-protocol_whitelist` en FFmpeg, sanitización de rutas, permisos de moderador en comandos administrativos, control de mismo canal de voz, cooldowns, límites de cola/duración y bloqueo de menciones `@everyone`/`@here`/roles.
- **Listo para GCP 24/7**: incluye `Dockerfile`, `docker-compose.yml`, script `systemd` y guía completa en [DEPLOY_GCP.md](DEPLOY_GCP.md).

---

## ¿Qué credenciales necesito?

| Variable en `.env` | ¿Obligatoria? | Costo | Descripción |
|---|---|---|---|
| `DISCORD_TOKEN` | **Sí** | Gratis | Bot Token desde [Discord Developer Portal](https://discord.com/developers/applications) (pestaña **Bot** → *Reset Token*) |
| `GROQ_API_KEY` | Opcional *(recomendada)* | Capa gratuita | API key de [GroqCloud](https://console.groq.com/keys) para modo `hybrid` o `groq` (`whisper-large-v3-turbo`) |
| `OPENAI_API_KEY` | Opcional | Pago por uso | Solo si eliges `STT_PROVIDER=openai` |
| YouTube API Key | **No** | — | `yt-dlp` busca y reproduce sin API key de YouTube |

> **Importante:** nunca subas `.env`, `cookies.txt` ni `counts.json` a GitHub (ya están protegidos en `.gitignore`).

---

## Instalación rápida (Windows)

```powershell
# 1. Crear entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar tus credenciales
Copy-Item .env.example .env
# Abre .env y pega tu DISCORD_TOKEN (y opcionalmente GROQ_API_KEY)

# 4. Ejecutar el bot
python bot.py
```

También puedes iniciarlo con doble clic en `start.bat`.

---

## Configurar el bot en Discord Developer Portal

1. Crea tu aplicación en https://discord.com/developers/applications → pestaña **Bot**:
   - Genera y copia el **Bot Token** en `DISCORD_TOKEN` dentro de `.env`.
   - Activa **Message Content Intent** en *Privileged Gateway Intents* y guarda.
   - *(Recomendado si es para uso personal)* Desactiva **Public Bot**.
2. En **OAuth2 → URL Generator**:
   - **Scopes:** `bot`, `applications.commands`
   - **Bot Permissions:** `View Channels`, `Send Messages`, `Embed Links`, `Read Message History`, `Connect`, `Speak`, `Use Voice Activity`
3. Abre la URL generada e invita el bot a tu servidor.

---

## Comandos principales

### Por voz (hablando tras `/join` o `!join`)
- **`El pichula, pone <canción o video>`** *(también `pon`, `poneme`, `reproduce esta canción ...`)*
- **`El pichula salta`** / **`para`** / **`pausa`** / **`sigue`**

### Por texto o slash (`/`)
- `/join` (`!join`) — Entra a tu canal de voz y activa la escucha
- `/play <canción o URL>` (`!play`, `!p`, `!pone`, `!pon`, `!musica`) — Reproduce música de YouTube
- `/skip`, `/stop`, `/pause`, `/resume`, `/queue`, `/volume <0-150>`
- `/count [@usuario]` (`!count`) — Muestra cuántas veces se dijo `"pichula"`
- `/voicedebug` *(Admin)* — Muestra en el chat lo que el bot transcribe
- `/voiceinterrupt` *(Admin)* — Alterna entre interrumpir la canción actual o añadir a la cola
- `/ayuda` (`!ayuda`) — Lista completa de comandos

---

## Despliegue 24/7 en Google Cloud Platform (GCP)

Sigue la guía paso a paso en **[DEPLOY_GCP.md](DEPLOY_GCP.md)** (compatible con `e2-micro` *Always Free* usando `systemd` o Docker Compose).

---

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
