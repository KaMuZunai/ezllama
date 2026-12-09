"""site/duckdns_update.py - keeps ezllama.duckdns.org on the server's current public address.

www.ezllama.eu is a CNAME to ezllama.duckdns.org, and the server sits behind a connection whose address changes.
Every INTERVAL seconds this asks DuckDNS to set the record to the address the request comes from, and writes a line
when the answer changes or an update fails.  site/deploy.sh runs it in the container "ezllama-duckdns".

    DUCKDNS_DOMAINS     the subdomain(s), comma-separated, without .duckdns.org (default: ezllama)
    DUCKDNS_TOKEN_FILE  a file holding the DuckDNS account's token (never in this repository)
    DUCKDNS_INTERVAL    seconds between updates (default 300)
"""
import os
import time
import urllib.request


def log(text):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), text, flush=True)


def main():
    domains = os.environ.get("DUCKDNS_DOMAINS", "ezllama")
    token = open(os.environ["DUCKDNS_TOKEN_FILE"]).read().strip()
    interval = int(os.environ.get("DUCKDNS_INTERVAL", "300"))
    log(f"keeping {domains}.duckdns.org on this network's address, every {interval} s")
    last = None
    while True:
        try:
            # the verbose answer: OK or KO, the address DuckDNS has stored, UPDATED or NOCHANGE
            url = f"https://www.duckdns.org/update?domains={domains}&token={token}&ip=&verbose=true"
            with urllib.request.urlopen(url, timeout=20) as r:
                answer = " ".join(r.read().decode("utf-8", "replace").split())
        except Exception as e:  # keep running whatever happens; the token must not reach the log
            answer = f"update failed: {type(e).__name__}"
        if answer != last:
            log(answer)
            last = answer
        time.sleep(interval)


if __name__ == "__main__":
    main()
