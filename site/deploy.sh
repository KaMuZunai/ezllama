#!/usr/bin/env bash
# site/deploy.sh - put the download page on the server and (re)start the small web server that serves it.
#
#   site/deploy.sh [user@host]          (default: artyom@glados)
#
# On the server: ~/ezllama-site/public holds the page, and the container "ezllama-site" (caddy:2, a plain file
# server) serves it on 127.0.0.1:8097 only. The server's public front end decides which names reach it; see
# site/README.md for the two entries it needs.
set -euo pipefail
cd "$(dirname "$0")"
HOST=${1:-artyom@glados}
PORT=8097

ssh "$HOST" 'mkdir -p ~/ezllama-site/public'
rsync -a --delete public/ "$HOST:ezllama-site/public/"
ssh "$HOST" "
  set -e
  if [ \"\$(docker inspect -f '{{.State.Running}}' ezllama-site 2>/dev/null)\" != true ]; then
    docker rm -f ezllama-site >/dev/null 2>&1 || true
    docker run -d --name ezllama-site --restart unless-stopped \
      -p 127.0.0.1:$PORT:80 -v \$HOME/ezllama-site/public:/srv:ro \
      caddy:2 caddy file-server --root /srv --listen :80 >/dev/null
  fi
  sleep 1
  curl -s -o /dev/null -w 'the page answers on the server: %{http_code}\n' http://127.0.0.1:$PORT/
"
