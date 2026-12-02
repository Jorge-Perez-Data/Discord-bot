# Guía para montar el bot 24/7 en Google Cloud Platform (GCP)

Esta guía deja tu bot corriendo 24/7 en una VM de **GCP Compute Engine** (compatible con la capa **Always Free `e2-micro`**).

---

## Paso 1 — Crear la VM en GCP (Always Free `e2-micro`)

### Opción A: Desde la consola web de GCP
1. Entra a **Compute Engine → Instancias de VM → Crear instancia**.
2. Configura exactamente esto para entrar en la capa **Always Free**:
   - **Nombre:** `pichula-bot`
   - **Región:** `us-east1` *(o `us-central1` / `us-west1` — obligatorias para Always Free)*
   - **Tipo de máquina:** `e2-micro` (2 vCPU compartidas, 1 GB RAM)
   - **Disco de arranque:** **Ubuntu 24.04 LTS**, tipo **Disco persistente estándar (`pd-standard`)**, tamaño **30 GB**
   - **Firewall:** no hace falta abrir ningún puerto entrante (el bot solo abre conexiones salientes hacia Discord, YouTube y Groq).
3. Haz clic en **Crear**.

### Opción B: Con Google Cloud CLI (`gcloud`)
```bash
gcloud compute instances create pichula-bot \
  --zone=us-east1-b \
  --machine-type=e2-micro \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB \
  --boot-disk-type=pd-standard
```

---

## Paso 2 — Subir el código a la VM (SIN `.venv` ni `.env`)

**Opción recomendada (Git privado):** sube el proyecto a un repo **privado** de GitHub (`.env`, `.venv`, `counts.json` y `cookies.txt` ya están ignorados en `.gitignore`) y en la VM haz `git clone`.

**Opción directa desde Windows (PowerShell con `gcloud`):**
```powershell
# 1. Crear carpeta en la VM
gcloud compute ssh pichula-bot --zone=us-east1-b --command="mkdir -p ~/pichula-bot/deploy"

# 2. Subir solo los archivos necesarios (sin .venv ni .env)
cd "C:\Users\Kyor\.gemini\antigravity\scratch\discord-voice-youtube-bot"
gcloud compute scp --zone=us-east1-b `
  bot.py config.py counter.py matcher.py transcriber.py voice_listener.py youtube_player.py `
  triggers.json requirements.txt requirements-cloud.txt .env.example Dockerfile .dockerignore docker-compose.yml `
  pichula-bot:~/pichula-bot/
gcloud compute scp --zone=us-east1-b deploy/setup-gcp-vm.sh deploy/pichula-bot.service pichula-bot:~/pichula-bot/deploy/
```

---

## Paso 3 — Instalar y arrancar 24/7 en la VM

Conéctate por SSH a tu VM (botón **SSH** en GCP o `gcloud compute ssh pichula-bot --zone=us-east1-b`).

### Opción 1 (más simple en `e2-micro`): Script automático con `systemd`
```bash
cd ~/pichula-bot
bash deploy/setup-gcp-vm.sh
```
*(Si usas una VM con 2 GB+ de RAM y quieres modo `hybrid` con Whisper local, corre `bash deploy/setup-gcp-vm.sh --full`.)*

Ahora edita tu `.env` en la VM:
```bash
nano ~/pichula-bot/.env
```
Para una **`e2-micro` (1 GB RAM)** deja estas claves configuradas:
```env
DISCORD_TOKEN=tu_bot_token_aqui
STT_PROVIDER=groq
GROQ_API_KEY=gsk_tu_key_de_groq_aqui
PLAYBACK_MODE=stream
```
Guarda (`Ctrl+O`, `Enter`, `Ctrl+X`) y arranca el servicio 24/7:
```bash
sudo systemctl restart pichula-bot
journalctl -u pichula-bot -f
```
Verás `Bot conectado como Pichula#9622` y el bot quedará encendido aunque cierres SSH o apagues tu PC.

---

### Opción 2: Con Docker Compose
Si prefieres correrlo en contenedor (requiere Docker instalado en la VM):
```bash
cd ~/pichula-bot
cp .env.example .env
chmod 600 .env
nano .env   # Configura DISCORD_TOKEN, STT_PROVIDER=groq y GROQ_API_KEY

mkdir -p data
docker compose up -d --build
docker compose logs -f
```
Los archivos `counts.json`, `triggers.json` y `cookies.txt` se guardan en `./data/`.

---

## Paso 4 (Solo si YouTube bloquea la IP de GCP)

Si en los logs de la VM aparece `Sign in to confirm you're not a bot` al pedir una canción:
1. En una sesión de navegador con una **cuenta secundaria/desechable de YouTube**, exporta las cookies en formato Netscape (`cookies.txt`, por ejemplo con la extensión *Get cookies.txt LOCALLY*).
2. Sube `cookies.txt` a la VM (en `~/pichula-bot/cookies.txt` si usas `systemd`, o `~/pichula-bot/data/cookies.txt` si usas Docker) con permisos privados:
   ```bash
   chmod 600 ~/pichula-bot/cookies.txt
   ```
3. Actívalo en `.env`:
   - Con `systemd`: `YTDLP_COOKIES_FILE=cookies.txt`
   - Con Docker: `YTDLP_COOKIES_FILE=/app/data/cookies.txt`
4. Reinicia el bot (`sudo systemctl restart pichula-bot` o `docker compose restart`).

---

## Paso 5 — Alerta de presupuesto (buena práctica en GCP)
1. En GCP ve a **Facturación → Presupuestos y alertas → Crear presupuesto**.
2. Pon un monto de **\$2 USD/mes** con alertas al 50%, 90% y 100%.
   - La VM `e2-micro` + 30 GB estándar es gratis; lo único que podría cobrar centavos es tráfico saliente por encima de 1 GB/mes (~30–40 MB por hora de música en Discord).

---

## Comandos útiles en la VM
```bash
# Ver estado
sudo systemctl status pichula-bot

# Ver logs en vivo
journalctl -u pichula-bot -f

# Reiniciar después de cambiar .env
sudo systemctl restart pichula-bot

# Actualizar yt-dlp si YouTube cambia algo
~/pichula-bot/.venv/bin/pip install -U yt-dlp && sudo systemctl restart pichula-bot
```
