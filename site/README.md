# The download page (www.ezllama.eu)

`public/` is the whole site: one page, its fonts, two screenshots of the app and a copy of the Linux install
script. The Download button points at `releases/latest/download/ezllama-setup.exe` on GitHub, so the page never
needs a change for a new version. The app does not depend on this site: it reads its updates from GitHub.

## On the server (glados)

`deploy.sh` copies `public/` to `~/ezllama-site/public` and keeps two containers running:

- `ezllama-site` (caddy:2 as a plain file server) serves the page on **127.0.0.1:8097** only.
- `ezllama-duckdns` (`duckdns_update.py`) keeps `ezllama.duckdns.org` on the server's public address, which
  changes; `www.ezllama.eu` is a CNAME to that name. It reads the DuckDNS token from the file named by
  `DUCKDNS_TOKEN_FILE` on the server (default: the one the dd2 updater uses; both names are in one DuckDNS account).

## How the name reaches the page

Ports 443 and 80 on glados belong to two Caddy containers of the dd2 project, `dd2-portal-caddy` and
`dd2rust-front`. Each has one entry for this site, added on 2026-12-09 to the files the containers read
(`/nvmepool/dd2server/caddy/Caddyfile` and `/nvmepool/dd2rust/front/Caddyfile`; the versions from before are
beside them as `Caddyfile.bak-pre-ezllama`). Caddy reloads a changed file on `docker kill -s USR1 <container>`
without dropping connections.

**These entries are not in the dd2 repository.** Its deploy scripts copy their own Caddyfiles over the ones on the
server, so the next `deploy.sh portal` (or the front's script) removes the site until the entries are added there
too:

In the portal's Caddyfile (HTTPS; the certificate comes from Let's Encrypt over TLS-ALPN like the other names):

```
www.ezllama.eu {
	tls {
		issuer acme {
			disable_http_challenge
		}
	}
	encode zstd gzip
	header {
		Strict-Transport-Security "max-age=31536000"
		-Server
	}
	reverse_proxy 127.0.0.1:8097
	log {
		output stdout
		format console
	}
}
```

In the front's Caddyfile (plain HTTP), before the catch-all `http://` block, so that `http://www.ezllama.eu`
leads to the page instead of the game server:

```
http://www.ezllama.eu {
	redir https://www.ezllama.eu{uri} permanent
}
```
