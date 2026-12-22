#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${TAILSCALE_VERSION:-1.106.6}"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) TS_ARCH="amd64" ;;
  aarch64|arm64) TS_ARCH="arm64" ;;
  *) echo "[tailscale-install] Unsupported architecture: $ARCH; optional Hermes route disabled." >&2; exit 0 ;;
esac

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

ARCHIVE="tailscale_${VERSION}_${TS_ARCH}.tgz"
URL="https://pkgs.tailscale.com/stable/$ARCHIVE"
mkdir -p "$ROOT_DIR/.render-tools"
echo "[tailscale-install] Downloading pinned Tailscale $VERSION ($TS_ARCH)"

if ! curl --fail --location --silent --show-error --connect-timeout 10 --max-time 120 "$URL" -o "$TMP_DIR/$ARCHIVE"; then
  echo "[tailscale-install] Download failed; Mojo will deploy without the optional Hermes route." >&2
  exit 0
fi

# Tailscale publishes per-file SHA-256 checksums next to the static binary archives.
if ! curl --fail --location --silent --show-error --connect-timeout 10 --max-time 20 "$URL.sha256" -o "$TMP_DIR/$ARCHIVE.sha256"; then
  echo "[tailscale-install] Checksum download failed; refusing the binary and leaving Hermes disabled." >&2
  exit 0
fi

EXPECTED="$(awk 'NR==1 {print $1}' "$TMP_DIR/$ARCHIVE.sha256" | tr '[:upper:]' '[:lower:]')"
ACTUAL="$(sha256sum "$TMP_DIR/$ARCHIVE" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
if [[ ! "$EXPECTED" =~ ^[0-9a-f]{64}$ || "$ACTUAL" != "$EXPECTED" ]]; then
  echo "[tailscale-install] SHA-256 verification failed; refusing the binary and leaving Hermes disabled." >&2
  exit 0
fi

if ! tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR"; then
  echo "[tailscale-install] Archive extraction failed; Mojo will deploy without Hermes connectivity." >&2
  exit 0
fi

SOURCE_DIR="$TMP_DIR/tailscale_${VERSION}_${TS_ARCH}"
if [[ ! -f "$SOURCE_DIR/tailscale" || ! -f "$SOURCE_DIR/tailscaled" ]]; then
  echo "[tailscale-install] Expected binaries missing from verified archive; Hermes remains disabled." >&2
  exit 0
fi

install -m 0755 "$SOURCE_DIR/tailscale" "$ROOT_DIR/.render-tools/tailscale"
install -m 0755 "$SOURCE_DIR/tailscaled" "$ROOT_DIR/.render-tools/tailscaled"
echo "[tailscale-install] Verified Tailscale binaries installed."
