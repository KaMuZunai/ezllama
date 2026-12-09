#!/usr/bin/env bash
# site/deploy.sh - put the download page on the server and (re)start the small web server that serves it.
#
#   site/deploy.sh [user@host]          (default: artyom@glados)
#
# On the server: ~/ezllama-site/public holds the page, and the container "ezllama-site" (caddy:2, a plain file
# server) serves it on 127.0.0.1:8097 only. The server's public front end decides which names reach it; see
# site/README.md for the two entries it needs. A second container, "ezllama-duckdns", keeps the name
# ezllama.duckdns.org (which www.ezllama.eu points at) on the server's changing public address; it reads the
# DuckDNS token from DUCKDNS_TOKEN_FILE on the server.
set -euo pipefail
cd "$(dirname "$0")"
HOST=${1:-artyom@glados}
PORT=8097
TOKEN_FILE=${DUCKDNS_TOKEN_FILE:-/nvmepool/dd2rust/duckdns/token}

ssh "$HOST" 'mkdir -p ~/ezllama-site/public ~/ezllama-site/duckdns'
rsync -a --delete public/ "$HOST:ezllama-site/public/"
rsync -a duckdns_update.py "$HOST:ezllama-site/duckdns/"
ssh "$HOST" "
  set -e
  if [ \"\$(docker inspect -f '{{.State.Running}}' ezllama-site 2>/dev/null)\" != true ]; then
    docker rm -f ezllama-site >/dev/null 2>&1 || true
    docker run -d --name ezllama-site --restart unless-stopped \
      -p 127.0.0.1:$PORT:80 -v \$HOME/ezllama-site/public:/srv:ro \
      caddy:2 caddy file-server --root /srv --listen :80 >/dev/null
  fi
  # the updater is started again every time, so that a changed script takes effect (it runs as the token's owner)
  docker rm -f ezllama-duckdns >/dev/null 2>&1 || true
  docker run -d --name ezllama-duckdns --restart unless-stopped --user \$(id -u):\$(id -g) \
    -v \$HOME/ezllama-site/duckdns:/cfg:ro -v $TOKEN_FILE:/run/duckdns-token:ro \
    -e DUCKDNS_TOKEN_FILE=/run/duckdns-token -e DUCKDNS_DOMAINS=ezllama \
    python:3.11-slim python -u /cfg/duckdns_update.py >/dev/null
  sleep 4
  curl -s -o /dev/null -w 'the page answers on the server: %{http_code}\n' http://127.0.0.1:$PORT/
  echo \"the address updater says: \$(docker logs --tail 1 ezllama-duckdns 2>&1)\"
"
