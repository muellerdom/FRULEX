#!/bin/bash
set -e

cd "$(dirname "$0")"

if [ ! -f cert.pem ] || [ ! -f key.pem ]; then
    echo "Erstelle selbst-signiertes Zertifikat..."
    openssl req -x509 -newkey rsa:4096 \
        -keyout key.pem -out cert.pem \
        -days 365 -nodes \
        -subj "/CN=localhost" \
        -addext "subjectAltName=IP:0.0.0.0,IP:127.0.0.1" \
        2>/dev/null
    echo "Zertifikat erstellt."
fi

HOST=$(hostname -I | awk '{print $1}')
echo ""
echo "  Lokal:   https://localhost:8000"
echo "  Netzwerk: https://${HOST}:8000"
echo ""
echo "  Hinweis: Browser warnt wegen selbst-signiertem Zertifikat."
echo "  'Erweitert' -> 'Trotzdem fortfahren' klicken."
echo ""

.venv/bin/python -m uvicorn webapp.app:app \
    --host 0.0.0.0 \
    --port 8000 \
    --ssl-keyfile key.pem \
    --ssl-certfile cert.pem \
    --reload
