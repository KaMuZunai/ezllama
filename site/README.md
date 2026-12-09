# The download page (www.ezllama.eu)

`public/` is the whole site: one page, its fonts and two screenshots of the app. The Download button points at
`releases/latest/download/ezllama-setup.exe` on GitHub, so the page never needs a change for a new version.

`deploy.sh` copies `public/` to `~/ezllama-site/public` on the server and runs the container `ezllama-site`
(caddy:2 as a plain file server) on **127.0.0.1:8097**. Nothing there is reachable from outside by itself.

## What the server's front end needs

On glados, port 443 belongs to `dd2-portal-caddy` and port 80 to `dd2rust-front`. Both are configured from the
dd2 repository, so these two entries belong there (they are not added by `deploy.sh`).

In the portal's Caddyfile (HTTPS, the certificate comes from Let's Encrypt over TLS-ALPN like the other names):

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
}
```

In the front's Caddyfile (plain HTTP), before the catch-all `http://` block, so that `http://www.ezllama.eu`
leads to the page instead of the game server:

```
http://www.ezllama.eu {
	redir https://www.ezllama.eu{uri} permanent
}
```

The app does not depend on this site: it reads its updates from GitHub.
