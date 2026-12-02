#!/usr/bin/env bash
# Script de instalación automática para VM Ubuntu/Debian en GCP Compute Engine.
# Uso:
#   bash deploy/setup-gcp-vm.sh          # Modo liviano (e2-micro, STT_PROVIDER=groq)
#   bash deploy/setup-gcp-vm.sh --full   # Modo completo (VMs >=2 GB RAM, incluye faster-whisper)

set -euo pipefail

BOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOT_USER="${SUDO_USER:-$USER}"
REQ_FILE="requirements-cloud.txt"

if [[ "${1:-}" == "--full" ]]; then
    REQ_FILE="requirements.txt"
fi

echo "==> [1/5] Instalando paquetes del sistema (python3, ffmpeg, libopus0, git)..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-pip \
    ffmpeg \
    libopus0 \
    git \
    ca-certificates

echo "==> [2/5] Configurando swap de 2 GB (útil en e2-micro de 1 GB RAM)..."
if ! swapon --show | grep -q "/swapfile"; then
    if [[ ! -f /swapfile ]]; then
        sudo fallocate -l 2G /swapfile
        sudo chmod 600 /swapfile
        sudo mkswap /swapfile
    fi
    sudo swapon /swapfile
    if ! grep -q "/swapfile" /etc/fstab; then
        echo "/swapfile none swap sw 0 0" | sudo tee -a /etc/fstab >/dev/null
    fi
fi

echo "==> [3/5] Creando entorno virtual e instalando dependencias ($REQ_FILE)..."
cd "$BOT_DIR"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r "$REQ_FILE"

echo "==> [4/5] Verificando archivo .env..."
if [[ ! -f "$BOT_DIR/.env" ]]; then
    cp "$BOT_DIR/.env.example" "$BOT_DIR/.env"
    chmod 600 "$BOT_DIR/.env"
    echo ""
    echo "[IMPORTANTE] Se creó $BOT_DIR/.env a partir de .env.example."
    echo "Edítalo ahora con: nano $BOT_DIR/.env"
    echo "Configura al menos DISCORD_TOKEN, STT_PROVIDER=groq y GROQ_API_KEY."
    echo ""
else
    chmod 600 "$BOT_DIR/.env"
fi

echo "==> [5/5] Instalando servicio systemd (pichula-bot.service)..."
sed -e "s|__BOT_USER__|$BOT_USER|g" -e "s|__BOT_DIR__|$BOT_DIR|g" \
    "$BOT_DIR/deploy/pichula-bot.service" | sudo tee /etc/systemd/system/pichula-bot.service >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable pichula-bot.service

echo ""
echo "=========================================================="
echo " Instalación lista."
echo " 1) Edita tus claves:       nano $BOT_DIR/.env"
echo " 2) Inicia el bot 24/7:     sudo systemctl restart pichula-bot"
echo " 3) Ver logs en vivo:       journalctl -u pichula-bot -f"
echo "=========================================================="
