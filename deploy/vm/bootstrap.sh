#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/bank-marketing-ml-analytics"
sudo mkdir -p "$APP_DIR/data"
sudo rsync -a --exclude='.git' ./ "$APP_DIR/"
python3 -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"

if [ ! -f "$APP_DIR/.env" ]; then
  cp "$APP_DIR/.env.example" "$APP_DIR/.env"
  echo "Populate BANK_API_KEY and SESSION_SECRET in $APP_DIR/.env before starting."
fi

cat <<'EOF' | sudo tee /etc/systemd/system/bank-analytics.service >/dev/null
[Unit]
Description=Bank Marketing ML Analytics v1.0.0 Service
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/bank-marketing-ml-analytics
EnvironmentFile=/opt/bank-marketing-ml-analytics/.env
ExecStart=/opt/bank-marketing-ml-analytics/venv/bin/python main.py serve
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now bank-analytics
