#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAILSCALED_PID=""
APP_PID=""

cleanup() {
  if [[ -n "$APP_PID" ]]; then
    kill -TERM "$APP_PID" 2>/dev/null || true
  fi
  if [[ -n "$TAILSCALED_PID" ]]; then
    kill -TERM "$TAILSCALED_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Prefer the long-lived Tailscale OAuth client secret. The CLI uses it to
# obtain a short-lived API token and mint a fresh tagged ephemeral auth key.
# TS_AUTHKEY remains as a temporary backwards-compatible fallback.
TS_OAUTH_SECRET="${TS_OAUTH_CLIENT_SECRET:-}"
if [[ -z "$TS_OAUTH_SECRET" && -n "${TS_AUTHKEY:-}" ]]; then
  TS_OAUTH_SECRET="$TS_AUTHKEY"
fi

if [[ -n "$TS_OAUTH_SECRET" ]]; then
  TS_BIN="$ROOT_DIR/.render-tools/tailscale"
  TSD_BIN="$ROOT_DIR/.render-tools/tailscaled"
  TS_SOCKET="/tmp/mojo-tailscaled.sock"

  if [[ -x "$TS_BIN" && -x "$TSD_BIN" ]]; then
    # Userspace mode needs no /dev/net/tun or privileged container access.
    # State is memory-only; each Render instance gets its own ephemeral node.
    "$TSD_BIN" \
      --tun=userspace-networking \
      --state=mem: \
      --socket="$TS_SOCKET" \
      --outbound-http-proxy-listen=127.0.0.1:1055 \
      >/tmp/mojo-tailscaled.log 2>&1 &
    TAILSCALED_PID=$!

    for _ in $(seq 1 20); do
      [[ -S "$TS_SOCKET" ]] && break
      sleep 1
    done

    if [[ -S "$TS_SOCKET" ]]; then
      if "$TS_BIN" --socket="$TS_SOCKET" up \
        --auth-key="${TS_OAUTH_SECRET}?ephemeral=true&preauthorized=true" \
        --advertise-tags=tag:mojo-render \
        --hostname=mojo-agent-render \
        --accept-dns=false \
        --accept-routes=false \
        --ssh=false; then
        unset TS_OAUTH_CLIENT_SECRET TS_AUTHKEY TS_OAUTH_SECRET

        ROUTE_OK="false"
        if [[ -n "${HERMES_API_URL:-}" ]]; then
          for attempt in $(seq 1 6); do
            if curl --fail --silent --max-time 3 \
              --noproxy "" --proxy http://127.0.0.1:1055 \
              "${HERMES_API_URL%/}/health" >/dev/null; then
              ROUTE_OK="true"
              break
            fi
            sleep 2
          done
        fi
        if [[ "$ROUTE_OK" == "true" ]]; then
          export HERMES_HTTP_PROXY_URL=http://127.0.0.1:1055
          echo "[tailscale] Connected with OAuth; Hermes private route health check passed."
        else
          echo "[tailscale] Tailnet login succeeded, but Hermes route check failed; Hermes stays unavailable." >&2
        fi
      else
        unset TS_OAUTH_CLIENT_SECRET TS_AUTHKEY TS_OAUTH_SECRET
        echo "[tailscale] OAuth login failed; Mojo will start without the optional Hermes extension." >&2
      fi
    else
      unset TS_OAUTH_CLIENT_SECRET TS_AUTHKEY TS_OAUTH_SECRET
      echo "[tailscale] Daemon socket did not appear; Mojo will start without Hermes connectivity." >&2
    fi
  else
    unset TS_OAUTH_CLIENT_SECRET TS_AUTHKEY TS_OAUTH_SECRET
    echo "[tailscale] Binaries missing; Mojo will start without Hermes connectivity." >&2
  fi
else
  echo "[tailscale] TS_OAUTH_CLIENT_SECRET is not configured; Mojo will start with Hermes disconnected." >&2
fi

# Hermes is optional: a failed private route must never take down Mojo's core bot.
python whatsapp_agent.py &
APP_PID=$!
set +e
wait "$APP_PID"
APP_EXIT=$?
set -e
APP_PID=""
exit "$APP_EXIT"
