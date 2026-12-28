import os
import time
import base64
import io
import tempfile
import re
import json
import threading
import logging
import sys
import traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from whatsapp_identity import (
    build_session_object_names,
    extract_bot_identities,
    is_message_from_bot_account,
)
from whatsapp_pairing import QRRotationCycle

# 1. LOAD CONFIGURATION FIRST
load_dotenv()

# Render starts this file as __main__, while admin_commands and other modules
# import it by its package name to access live session helpers. Register the
# running module under that import name before those imports happen, otherwise
# Python executes a second copy with fresh identity/session globals and starts
# a second client + health server.
if __name__ == "__main__":
    sys.modules["whatsapp_agent"] = sys.modules[__name__]


class _SuppressReminderPolling(logging.Filter):
    """Filters out the httpx 'HTTP Request' lines from the reminder scheduler's
    own polling specifically — those fire every 30s forever and drown out
    everything else. Every OTHER httpx log (Supabase writes, Groq/Gemini calls,
    contacts lookups) stays visible, since those are what actually help when
    debugging a real conversation."""
    def filter(self, record):
        return "/reminders?" not in record.getMessage()


logging.getLogger("httpx").addFilter(_SuppressReminderPolling())

log = logging.getLogger("mojo")

from openai import OpenAI, RateLimitError
from neonize.client import NewClient
from neonize.events import (
    MessageEv,
    ConnectedEv,
    PairStatusEv,
    DisconnectedEv,
    LoggedOutEv,
    ConnectFailureEv,
    StreamReplacedEv,
    KeepAliveTimeoutEv,
    KeepAliveRestoredEv,
)
from neonize.utils import build_jid
from neonize.utils.enum import Presence
import resilience
import session_store
from supabase import create_client, Client

# Import this AFTER load_dotenv() so it can see the variables
import admin_commands
import file_ops
import onedrive_auth
import bot_voice
import voice_pipeline  # voice note -> typed-equivalent text (single front door)

# Local file logging as early as possible (captures boot noise). Ephemeral on Render Free.
import mojo_logging
mojo_logging.setup_logging()

import time as _time

def _timed(label):
    class Timer:
        def __enter__(self):
            self.start = _time.perf_counter()
            return self
        def __exit__(self, *args):
            ms = (_time.perf_counter() - self.start) * 1000
            print(f"[TIMING] {label}: {ms:.0f} ms")
    return Timer()


DEFAULT_UTC_OFFSET = 5.0  # Default to Pakistan Standard Time (+5)
DEFAULT_TIMEZONE = "Asia/Karachi"
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

RELATIVE_TIME_RE = re.compile(
    r'\b(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b', re.IGNORECASE
)
CLOCK_TIME_RE = re.compile(r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b', re.IGNORECASE)
UNIT_SECONDS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
}
TZ_OFFSET_RE = re.compile(
    r'(?:timezone|time\s*zone|utc|gmt)\s*(?:is|=|:)?\s*([+-]?\d{1,2}(?:[:.]\d{2})?)', re.IGNORECASE
)


# --- CHOOSE YOUR FREE AI PROVIDER ---

# OPTION 1: Google Gemini (Generous free tier: 1500 req/day)
# client_ai = OpenAI(
#     api_key=os.getenv("GEMINI_API_KEY"),
#     base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
# )
# MODEL_NAME = "gemini-1.5-flash" 

# OPTION 2: Groq (Blazing fast Llama 3 models)
# To use Groq instead, comment out Option 1 above, and uncomment this:

client_ai = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    max_retries=0
)
MODEL_NAME = "openai/gpt-oss-120b"
WHISPER_MODEL = "whisper-large-v3-turbo"  # Groq's fast/cheap dedicated transcription model

# Gemini comes in specifically for what Groq/Llama isn't built for: reading images,
# documents, and PDFs. Groq stays the default for fast text replies below — this is
# additive, not a replacement.
client_gemini = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=1,  # avoid nested retry storms with our own backoff
)
GEMINI_MODEL = "gemini-3.6-flash"  # current GA Flash model as of mid-2026

# Load Business Information
with open("business_info.txt", "r", encoding="utf-8") as f:
    BUSINESS_KNOWLEDGE = f.read()

# --- SUPABASE SETUP ---
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(supabase_url, supabase_key)


# --- SESSION FILE + RENDER HEALTH ---
LOCAL_SESSION_FILE = "whatsapp_session.db"
SESSION_BUCKET = "wa-sessions"

# OWNER_SENDER_ID is the human administrator. The linked WhatsApp account is
# discovered from Neonize's Device record after the QR scan; it is never configured.
WA_AGENT_ID = (os.environ.get("WA_AGENT_ID") or "mojo").strip().lower()
if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", WA_AGENT_ID):
    raise ValueError("WA_AGENT_ID must be 1-64 lowercase letters, digits, '_' or '-'")

# Backups are scoped to the stable agent profile, not a phone number that may be
# unknown until after pairing. A different concurrent bot uses a different WA_AGENT_ID.
SESSION_OBJECT, SESSION_PREVIOUS_OBJECT = build_session_object_names(WA_AGENT_ID)
# Snapshot every 5 minutes; SQLite hashing prevents needless Storage uploads.
SESSION_UPLOAD_INTERVAL_SEC = int(os.environ.get("SESSION_UPLOAD_SEC", "300"))
ALLOW_NEW_WA_SESSION = (os.environ.get("ALLOW_NEW_WA_SESSION") or "0").strip().lower() in (
    "1", "true", "yes", "on"
)
# One-time, short-lived browser pairing access. Never put this value in a URL or logs.
WA_PAIRING_TOKEN = (os.environ.get("WA_PAIRING_TOKEN") or "").strip()
try:
    WA_PAIRING_TOKEN_TTL_SECONDS = max(
        300, min(int(os.environ.get("WA_PAIRING_TOKEN_TTL_SECONDS", "3600")), 7200)
    )
except (TypeError, ValueError):
    WA_PAIRING_TOKEN_TTL_SECONDS = 3600
_PAIRING_TOKEN_STARTED_AT = time.time()
_pairing_access_revoked = False
_pairing_lock = threading.RLock()
_pairing_qr_state = QRRotationCycle(max_rotations=6)
_pairing_qr_image_data_uri = None
_pairing_qr_restart_worker_active = False

# Explicitly quarantine a still-readable but server-revoked session and request a
# fresh QR pairing. Leave this OFF normally; turn it off after the new pair is backed up.
FORCE_NEW_WA_SESSION = (os.environ.get("FORCE_NEW_WA_SESSION") or "0").strip().lower() in (
    "1", "true", "yes", "on"
)


def _request_pairing_qr_cycle_restart(active_client):
    """Stop the current unauthenticated socket outside Neonize's QR callback."""
    global _pairing_qr_restart_worker_active
    with _pairing_lock:
        if _pairing_qr_restart_worker_active:
            return
        _pairing_qr_restart_worker_active = True

    def worker():
        global _pairing_qr_restart_worker_active
        try:
            # Let the Go callback unwind before cancelling the connection.
            time.sleep(0.25)
            if not _session_connected_once:
                active_client.stop()
        except Exception as exc:
            log.warning("PAIRING_QR_RESTART stop failed: %s", type(exc).__name__)
        finally:
            with _pairing_lock:
                _pairing_qr_restart_worker_active = False
            # If the native socket did not return after Stop(), let Render restart
            # the whole process rather than leaving the QR page stuck forever.
            time.sleep(8)
            if _pairing_qr_state.restart_requested and not _session_connected_once:
                log.critical("PAIRING_QR_RESTART watchdog forcing process restart")
                os._exit(75)

    threading.Thread(target=worker, name="whatsapp-qr-cycle-restart", daemon=True).start()


def _capture_live_pairing_qr(active_client, qr_payload):
    """Capture WhatsApp's native rotating QR and restart after six expired scans."""
    global _pairing_qr_image_data_uri
    if not FORCE_NEW_WA_SESSION or not WA_PAIRING_TOKEN or _session_connected_once:
        return

    restart = False
    with _pairing_lock:
        action = _pairing_qr_state.accept(qr_payload, connected=_session_connected_once)
        if action == "qr":
            try:
                import segno
                image_buffer = io.BytesIO()
                segno.make_qr(bytes(qr_payload)).save(
                    image_buffer, kind="png", scale=8, border=4
                )
                _pairing_qr_image_data_uri = (
                    "data:image/png;base64,"
                    + base64.b64encode(image_buffer.getvalue()).decode("ascii")
                )
                log.info(
                    "PAIRING_QR_READY rotation=%s/6 generation=%s cycle=%s fingerprint=%s unique=%s",
                    _pairing_qr_state.rotation,
                    _pairing_qr_state.generation,
                    _pairing_qr_state.cycle,
                    _pairing_qr_state.fingerprint,
                    _pairing_qr_state.snapshot()["unique_qrs"],
                )
            except Exception as exc:
                _pairing_qr_image_data_uri = None
                log.warning("PAIRING_QR_RENDER failed: %s", type(exc).__name__)
        elif action == "duplicate":
            log.debug(
                "PAIRING_QR_DUPLICATE ignored rotation=%s generation=%s",
                _pairing_qr_state.rotation,
                _pairing_qr_state.generation,
            )
        elif action == "restart":
            _pairing_qr_image_data_uri = None
            restart = True
            log.warning(
                "PAIRING_QR_ROTATIONS_EXHAUSTED count=%s generation=%s; restarting login cycle",
                _pairing_qr_state.rotation,
                _pairing_qr_state.generation,
            )

    if restart:
        _request_pairing_qr_cycle_restart(active_client)


# Set once at startup by get_session_path(). True = laptop/dev → never touch the
# shared production session bucket.
IS_LOCAL_MODE = False

# Last verified snapshot fingerprint and diagnostics.
_last_session_upload = {"size": None, "mtime": None}
_session_backup_state = {"sha256": None, "uploaded_at": None, "last_error": None}
_session_upload_lock = threading.Lock()
_session_backup_worker_lock = threading.Lock()
_session_backup_worker_active = False
_session_connected_once = False
_session_invalidated = False
_session_identity_verified = False
# Once WhatsApp replaces this process's stream, it is no longer the session owner.
# Never let a draining Render instance race the new owner for the shared backup keys.
_session_upload_suspended = False
_session_restore_source = "not_attempted"


def _is_cloud_host() -> bool:
    """True when running on Render (or forced cloud). File presence is NOT a signal.

    Bug this fixes: after the first bucket download (or any in-place process
    restart) whatsapp_session.db exists on disk. The old heuristic treated that
    as 'local mode' and disabled uploads on the live Render service.
    """
    force_cloud = (os.environ.get("FORCE_CLOUD_SESSION") or "").strip().lower()
    if force_cloud in ("1", "true", "yes", "on"):
        return True
    force_local = (os.environ.get("LOCAL_MODE") or "").strip().lower()
    if force_local in ("1", "true", "yes", "on"):
        return False
    # Render sets these on every service; any one is enough.
    if (
        os.environ.get("RENDER")
        or os.environ.get("RENDER_SERVICE_ID")
        or os.environ.get("RENDER_EXTERNAL_URL")
        or os.environ.get("RENDER_INSTANCE_ID")
    ):
        return True
    return False


# WhatsApp may unlink companion devices after extended inactivity. WebSocket and
# Presence.AVAILABLE keepalives are best-effort signals; WhatsApp does not document
# them as a guarantee against server-side unlinking. Keep the cadence conservative,
# and rely on verified session backups + LoggedOutEv alerts for recovery.
# Override with PRESENCE_KEEPALIVE_HOURS (float hours, min 0.5). Set 0 to disable.
PRESENCE_KEEPALIVE_HOURS = float(os.environ.get("PRESENCE_KEEPALIVE_HOURS", "6"))
_presence_keepalive_started = False
_presence_keepalive_lock = threading.Lock()
_presence_state_lock = threading.Lock()
_presence_keepalive_thread = None
_presence_keepalive_interval_sec = 0
_presence_next_tick_at = None
_presence_last_tick_at = None
_last_presence_sent_at = None
_presence_last_attempt_at = None
_presence_success_count = 0
_presence_failure_count = 0
_presence_skipped_disconnected = 0
_presence_last_error = None


def _session_file_stat():
    """Return (size, mtime) for the local session file, or None if missing."""
    try:
        st = os.stat(LOCAL_SESSION_FILE)
        return (st.st_size, st.st_mtime)
    except OSError:
        return None


def _download_session_from_bucket():
    """Restore a valid linked-device session; never silently start a fresh cloud pairing."""
    global _session_restore_source
    result = session_store.restore_session_from_storage(
        supabase.storage,
        SESSION_BUCKET,
        LOCAL_SESSION_FILE,
        primary_object=SESSION_OBJECT,
        previous_object=SESSION_PREVIOUS_OBJECT,
        allow_new_session=ALLOW_NEW_WA_SESSION,
    )
    _session_restore_source = result.get("source") or (
        "new_pairing_allowed" if result.get("allow_new_session") else "none"
    )
    if result.get("restored"):
        print(
            f"[SESSION] Restored verified linked-device DB from "
            f"'{SESSION_BUCKET}/{result['source']}' ({result.get('bytes')} bytes, "
            f"{result.get('devices')} device record(s))"
        )
    else:
        print(
            "[SESSION] No valid remote session found; ALLOW_NEW_WA_SESSION is explicitly enabled. "
            "A fresh QR pairing may be created."
        )
    return bool(result.get("restored"))


def _upload_session_to_bucket(force: bool = False) -> dict:
    """Create a consistent SQLite snapshot and verify the Supabase object after upload."""
    if _session_upload_suspended:
        return {"ok": False, "skipped": True, "reason": "stream_replaced"}
    if IS_LOCAL_MODE:
        return {"ok": False, "skipped": True, "reason": "local_mode"}
    if _session_invalidated:
        return {"ok": False, "skipped": True, "reason": "whatsapp_logged_out"}
    if not _session_identity_verified or not BOT_PN:
        return {"ok": False, "skipped": True, "reason": "agent_identity_unverified"}
    if not _session_connected_once:
        return {"ok": False, "skipped": True, "reason": "not_connected_yet"}
    if not force:
        try:
            if not client.is_connected:
                return {"ok": False, "skipped": True, "reason": "client_disconnected"}
        except Exception:
            return {"ok": False, "skipped": True, "reason": "connection_state_unavailable"}

    stat = _session_file_stat()
    if not stat:
        return {"ok": False, "skipped": True, "reason": "no_local_file"}

    size, mtime = stat
    # Never back up a valid SQLite database unless its linked-device JID belongs
    # to the account detected from the live Neonize Device record.
    if not session_store.session_matches_phone_number(LOCAL_SESSION_FILE, BOT_PN):
        return {"ok": False, "skipped": True, "reason": "session_database_identity_mismatch"}
    with _session_upload_lock:
        try:
            result = session_store.backup_session_to_storage(
                supabase.storage,
                SESSION_BUCKET,
                LOCAL_SESSION_FILE,
                primary_object=SESSION_OBJECT,
                previous_object=SESSION_PREVIOUS_OBJECT,
                known_sha256=_session_backup_state.get("sha256"),
                force=force,
            )
            _last_session_upload["size"] = result.get("bytes", size)
            _last_session_upload["mtime"] = mtime
            if not result.get("skipped"):
                _session_backup_state["sha256"] = result.get("sha256")
                _session_backup_state["uploaded_at"] = result.get("uploaded_at")
                _session_backup_state["last_error"] = None
                print(
                    f"[SESSION] Verified Supabase snapshot ({result.get('bytes')} bytes, "
                    f"devices={result.get('devices')}, previous_rotated={result.get('rotated_previous')})"
                )
            else:
                print(
                    f"[SESSION] Snapshot unchanged ({result.get('bytes')} bytes, "
                    f"sha256={str(result.get('sha256') or '')[:12]}); remote upload skipped"
                )
            return {**result, "forced": force}
        except Exception as e:
            _session_backup_state["last_error"] = type(e).__name__
            log.exception("[SESSION] Verified backup failed")
            try:
                resilience.notify_owner(
                    "⚠️ Mojo could not verify its WhatsApp session backup in Supabase. "
                    "The last-known-good object was preserved; check /sessionstatus and Render logs.",
                    key="wa-session-backup-failed",
                    cooldown_s=3600,
                )
            except Exception:
                pass
            return {
                "ok": False,
                "skipped": False,
                "error_type": type(e).__name__,
                "bytes": size,
            }


def _queue_session_backup(reason: str = "connected"):
    """Run the first/after-reconnect snapshot off the Neonize event thread."""
    global _session_backup_worker_active
    if IS_LOCAL_MODE or _session_invalidated or _session_upload_suspended:
        return False
    with _session_backup_worker_lock:
        if _session_backup_worker_active:
            return False
        _session_backup_worker_active = True

    def worker():
        global _session_backup_worker_active
        try:
            time.sleep(2)  # let the login/device row finish committing before snapshotting
            if _session_invalidated:
                return
            result = _upload_session_to_bucket(force=True)
            if result.get("ok"):
                log.info("SESSION_BACKUP connected-trigger reason=%s skipped=%s", reason, result.get("skipped"))
                if FORCE_NEW_WA_SESSION and not result.get("skipped"):
                    _session_owner_alert(
                        "✅ Mojo's new WhatsApp linked-device session has been backed up and "
                        "verified in Supabase. Now set FORCE_NEW_WA_SESSION=0 (or remove it) "
                        "in Render and allow the service to redeploy; otherwise the next restart "
                        "will intentionally request another fresh QR.",
                        key="wa-new-session-backed-up",
                        cooldown_s=86400,
                    )
        except Exception:
            log.exception("[SESSION] Connected-trigger backup worker failed")
        finally:
            with _session_backup_worker_lock:
                _session_backup_worker_active = False

    threading.Thread(target=worker, name="session-backup-on-connect", daemon=True).start()
    return True


def get_session_path():
    """
    Resolve the session DB path and set IS_LOCAL_MODE.

    Cloud: require a valid linked-device SQLite record from local storage or one of
    the Supabase current/previous snapshots. If neither can be verified, fail closed
    unless ALLOW_NEW_WA_SESSION=1 explicitly authorizes a fresh QR pairing.

    Local development deliberately remains isolated from the shared Supabase bucket.
    """
    global IS_LOCAL_MODE, _session_restore_source

    if _is_cloud_host():
        IS_LOCAL_MODE = False
        if FORCE_NEW_WA_SESSION:
            quarantined = session_store.prepare_fresh_session(LOCAL_SESSION_FILE)
            _session_restore_source = "forced_new_pairing"
            print(
                "[SESSION] FORCE_NEW_WA_SESSION=1 — quarantined local session files "
                f"({len(quarantined)}); Supabase primary/previous backups are preserved. "
                "Waiting for a deliberate new QR pairing."
            )
            return LOCAL_SESSION_FILE
        if os.path.exists(LOCAL_SESSION_FILE):
            validation = session_store.inspect_session_database(LOCAL_SESSION_FILE)
            if validation["ok"]:
                _session_restore_source = "local_existing"
                print(
                    f"[SESSION] Cloud host + valid session for agent profile '{WA_AGENT_ID}' "
                    f"({validation['bytes']} bytes, {validation['devices']} device record(s)); uploads ENABLED"
                )
                return LOCAL_SESSION_FILE
            else:
                print(
                    f"[SESSION] Local cloud DB is not a valid linked-device session "
                    f"({validation['reason']}); trying Supabase snapshots..."
                )
        else:
            print("[SESSION] Cloud host has no local DB; restoring a verified Supabase snapshot...")
        _download_session_from_bucket()
        return LOCAL_SESSION_FILE

    # Laptop / explicit local: never read or write the shared production bucket.
    IS_LOCAL_MODE = True
    if os.path.exists(LOCAL_SESSION_FILE):
        print("[SESSION] Local host + session file → local mode (Supabase uploads DISABLED)")
    else:
        print("[SESSION] Local host, no session file → local mode (fresh QR; uploads DISABLED)")
    return LOCAL_SESSION_FILE


def get_session_upload_status() -> dict:
    """Status for /sessionstatus and owner diagnostics; never includes session contents."""
    stat = _session_file_stat()
    validation = session_store.inspect_session_database(LOCAL_SESSION_FILE) if stat else {
        "ok": False, "reason": "missing_file", "bytes": 0, "devices": 0
    }
    return {
        "local_mode": IS_LOCAL_MODE,
        "cloud_host": _is_cloud_host(),
        "path": LOCAL_SESSION_FILE,
        "exists": stat is not None,
        "bytes": stat[0] if stat else 0,
        "mtime": stat[1] if stat else None,
        "session_database_valid": validation.get("ok", False),
        "session_database_reason": validation.get("reason"),
        "linked_device_records": validation.get("devices", 0),
        "last_upload_bytes": _last_session_upload["size"],
        "last_upload_mtime": _last_session_upload["mtime"],
        "last_upload_sha256": _session_backup_state.get("sha256"),
        "last_upload_at": _session_backup_state.get("uploaded_at"),
        "last_upload_error": _session_backup_state.get("last_error"),
        "connected_once": _session_connected_once,
        "whatsapp_logged_out": _session_invalidated,
        "upload_suspended": _session_upload_suspended,
        "restore_source": _session_restore_source,
        "allow_new_session": ALLOW_NEW_WA_SESSION,
        "force_new_session": FORCE_NEW_WA_SESSION,
        "agent_id": WA_AGENT_ID,
        "bot_identity_detected": bool(BOT_PN),
        "bot_identity_verified": _session_identity_verified,
        "interval_sec": SESSION_UPLOAD_INTERVAL_SEC,
        "bucket": f"{SESSION_BUCKET}/{SESSION_OBJECT} (+ {SESSION_PREVIOUS_OBJECT})",
    }

def _resolve_git_sha() -> str:
    """Best-effort running commit for /health (deploy verification)."""
    import os
    import subprocess

    for key in (
        "RENDER_GIT_COMMIT",
        "GIT_COMMIT",
        "SOURCE_VERSION",
        "COMMIT_SHA",
        "GITHUB_SHA",
    ):
        v = (os.environ.get(key) or "").strip()
        if v:
            return v[:40]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode().strip()[:40]
    except Exception:
        return "unknown"


_GIT_SHA = None  # resolved once at health-server start


def start_health_server():
    """Minimal HTTP health endpoint for Render free tier + UptimeRobot.

    GET /health returns plain text including git SHA so deploy checks can
    verify the running commit (not just HTTP 200).
    """
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    import os

    global _GIT_SHA
    port = int(os.environ.get("PORT", 10000))
    _GIT_SHA = _resolve_git_sha()
    body = f"ok sha={_GIT_SHA}\n".encode("utf-8")

    class HealthHandler(BaseHTTPRequestHandler):
        def _send_ok(self):
            self.send_response(200)
            self.send_header("Content-type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Git-Sha", _GIT_SHA or "unknown")
            self.end_headers()
            self.wfile.write(body)

        def _diag(self, path):
            """Out-of-band admin channel: works even when the WhatsApp pipeline is wedged.
            Disabled unless DIAG_TOKEN is set. GET /diag?token=...  |  GET /diag/restart?token=..."""
            from urllib.parse import urlparse, parse_qs
            import json as _json
            q = parse_qs(urlparse(self.path).query)
            tok = (q.get("token") or [self.headers.get("X-Diag-Token", "")])[0]
            if not resilience.diag_authorized(tok):
                self.send_response(404)  # don't advertise the endpoint
                self.end_headers()
                return
            if path == "/diag/restart":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"restarting\n")
                self.wfile.flush()
                resilience._raw_stderr("[DIAG] restart requested via /diag/restart")
                threading.Timer(0.5, lambda: os._exit(75)).start()
                return
            data = _json.dumps(resilience.diag_payload(_GIT_SHA or ""), indent=1).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status, payload):
            import json as _json
            data = _json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _pair_page(self):
            page = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>Link Mojo to WhatsApp</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#0b1020;color:#edf2ff}
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:18px}
main{width:min(100%,460px);background:#151d32;border:1px solid #2c3854;border-radius:20px;padding:24px;box-shadow:0 18px 60px #0006;text-align:center}
h1{font-size:25px;margin:0 0 10px}p{color:#b9c5dc;line-height:1.55}
label{display:block;text-align:left;margin:18px 0 8px;font-weight:650}
input{width:100%;padding:14px;border-radius:10px;border:1px solid #435273;background:#0c1427;color:#fff;font-size:16px}
button{border:0;border-radius:10px;padding:13px 16px;background:#29b56f;color:#061b11;font-weight:750;font-size:15px;cursor:pointer;margin-top:14px;width:100%}
button:disabled{opacity:.55;cursor:wait}.qr-wrap{display:grid;place-items:center;background:#fff;border-radius:16px;padding:14px;margin:18px auto;min-height:270px;width:min(100%,300px)}
#qr{display:block;width:100%;height:auto;image-rendering:pixelated}#qr[hidden]{display:none}
.status{font-size:14px;min-height:42px}.note{font-size:12px;color:#90a0bc}.success{color:#9df0bd}.error{color:#ffb6b6}.rotation{font-weight:750;color:#dce7ff}.fingerprint{font-size:12px;color:#91a5c5;font-family:ui-monospace,monospace;margin-top:-8px}
</style>
</head>
<body><main>
<h1>Link Mojo to WhatsApp</h1>
<p>Enter the temporary access token to open the live QR. Scan it from the WhatsApp account you want Mojo to use.</p>
<form id="pairForm">
<label for="token">Temporary pairing access token</label>
<input id="token" type="password" autocomplete="off" required placeholder="Paste the access token">
<button id="start" type="submit">Start live QR pairing</button>
</form>
<div id="live" hidden>
<div class="rotation" id="rotation">Preparing QR rotation…</div>
<div class="qr-wrap"><img id="qr" alt="Live WhatsApp linking QR code" hidden></div>
<div class="fingerprint" id="fingerprint">Waiting for first QR image</div>
<p class="status" id="status" role="status">Waiting for WhatsApp to issue a QR…</p>
<p class="note">On your phone: WhatsApp → Linked devices → Link a device, then scan this QR. The QR refreshes automatically. Six unscanned rotations trigger a fresh pairing cycle.</p>
</div>
<p id="message" class="note" role="status">Your token is sent only in the HTTPS request body, never in the page URL.</p>
</main>
<script>
const form=document.getElementById('pairForm'), start=document.getElementById('start');
const message=document.getElementById('message'), live=document.getElementById('live');
const qr=document.getElementById('qr'), statusEl=document.getElementById('status');
const rotationEl=document.getElementById('rotation');
const fingerprintEl=document.getElementById('fingerprint');
let token='', lastGeneration=0, pollTimer=null, busy=false, stopped=false;
async function poll(){
 if(busy||stopped)return; busy=true;
 try{
  const response=await fetch('/pair/live',{method:'POST',headers:{'Content-Type':'application/json'},cache:'no-store',body:JSON.stringify({token,last_generation:lastGeneration})});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||'Live pairing is unavailable.');
  if(data.status==='connected'){
   stopped=true;clearInterval(pollTimer);qr.hidden=true;rotationEl.textContent='WhatsApp linked';
   statusEl.textContent='Mojo is connected. QR rotation has stopped.';statusEl.className='status success';
   message.textContent='Account detected successfully. You can close this page.';message.className='note success';return;
  }
  if(data.status==='qr'){
   if(data.generation!==lastGeneration){
    if(data.image){
     qr.onload=()=>{fingerprintEl.textContent='QR image verified • '+data.fingerprint+' • '+new Date().toLocaleTimeString();};
     qr.onerror=()=>{statusEl.textContent='The new QR image failed to render. Waiting for the next QR update.';statusEl.className='status error';};
     qr.src=data.image;qr.hidden=false;lastGeneration=data.generation;
    }else{
     statusEl.textContent='A new QR was issued, waiting for its image payload…';statusEl.className='status';
    }
   }
   rotationEl.textContent='Cycle '+data.cycle+' • QR '+data.rotation+' / 6';
   if(data.fingerprint&&!fingerprintEl.textContent.startsWith('QR image verified • '+data.fingerprint)){
    fingerprintEl.textContent='QR payload • '+data.fingerprint;
   }
   statusEl.textContent='Scan this QR with the WhatsApp account you want to link. Each QR replacement is versioned and verified on screen.';
   statusEl.className='status success';
  }else if(data.status==='restarting'){
   qr.hidden=true;rotationEl.textContent='Cycle '+data.cycle+' • restarting pairing';
   fingerprintEl.textContent='Last QR expired • '+(data.fingerprint||'');
   statusEl.textContent='WhatsApp reported '+(data.restart_reason||'login timeout')+'. Mojo is restarting the QR cycle automatically.';
  }else{
   qr.hidden=true;rotationEl.textContent='Cycle '+(data.cycle||1)+' • waiting for QR';
   fingerprintEl.textContent='Waiting for a new, unique QR payload';
   statusEl.textContent='Waiting for WhatsApp to issue the next live QR…';
  }
 }catch(err){
  statusEl.textContent=err.message;statusEl.className='status error';
  if(/invalid or expired|unauthorized/i.test(err.message)){stopped=true;clearInterval(pollTimer);}
 }finally{busy=false;}
}
form.addEventListener('submit',async(e)=>{
 e.preventDefault();token=document.getElementById('token').value;
 start.disabled=true;start.textContent='Opening live pairing…';message.textContent='';
 try{
  const response=await fetch('/pair/live',{method:'POST',headers:{'Content-Type':'application/json'},cache:'no-store',body:JSON.stringify({token,last_generation:0})});
  const data=await response.json();if(!response.ok)throw new Error(data.error||'Pairing could not be started.');
  form.hidden=true;live.hidden=false;stopped=false;lastGeneration=0;
  if(data.status==='connected'){
   stopped=true;rotationEl.textContent='WhatsApp linked';statusEl.textContent='Mojo is already connected.';statusEl.className='status success';
  }else{
   await poll();pollTimer=setInterval(poll,1500);
  }
 }catch(err){message.textContent=err.message;message.className='note error';}
 finally{start.disabled=false;start.textContent='Start live QR pairing';}
});
</script>
</body></html>"""
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def _pair_live(self):
            import hmac
            import json as _json

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2048:
                    self._send_json(400, {"ok": False, "error": "Invalid request."})
                    return
                payload = _json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid request."})
                return

            supplied = str(payload.get("token") or "")
            if (
                not WA_PAIRING_TOKEN
                or time.time() - _PAIRING_TOKEN_STARTED_AT > WA_PAIRING_TOKEN_TTL_SECONDS
                or not hmac.compare_digest(supplied, WA_PAIRING_TOKEN)
            ):
                self._send_json(404, {"ok": False, "error": "Pairing access is invalid or expired."})
                return

            # A successful scan revokes new pairing actions, but this endpoint still
            # reports the completed state to the already-authorized browser.
            if _session_connected_once:
                self._send_json(200, {"ok": True, "status": "connected"})
                return
            if _pairing_access_revoked or not FORCE_NEW_WA_SESSION:
                self._send_json(409, {"ok": False, "error": "Live pairing is not enabled."})
                return

            try:
                last_generation = int(payload.get("last_generation", 0))
            except (TypeError, ValueError):
                last_generation = 0

            with _pairing_lock:
                state = _pairing_qr_state.snapshot()
                image = (
                    _pairing_qr_image_data_uri
                    if state["generation"] != last_generation
                    else None
                )
            response = {
                "ok": True,
                "status": state["status"],
                "generation": state["generation"],
                "cycle": state["cycle"],
                "rotation": state["rotation"],
                "rotation_limit": state["max_rotations"],
                "fingerprint": state["fingerprint"],
                "unique_qrs": state["unique_qrs"],
                "restart_reason": state["restart_reason"],
                "image": image,
            }
            self._send_json(200, response)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/health", "/healthz"):
                self._send_ok()
            elif path in ("/diag", "/diag/restart"):
                self._diag(path)
            elif path == "/pair":
                self._pair_page()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/pair/live":
                self._pair_live()
            else:
                self.send_response(404)
                self.end_headers()

        def do_HEAD(self):
            # UptimeRobot (and many monitors) use HEAD
            path = self.path.split("?", 1)[0]
            if path in ("/", "/health", "/healthz"):
                self.send_response(200)
                self.send_header("Content-type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Git-Sha", _GIT_SHA or "unknown")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return  # silence access logs

    def run():
        server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
        print(
            f"[HEALTH] Listening on 0.0.0.0:{port}  "
            f"(GET/HEAD / /health /healthz) sha={_GIT_SHA}"
        )
        server.serve_forever()

    t = threading.Thread(target=run, daemon=True)
    t.start()

def start_session_uploader(interval_seconds=None):
    """
    Periodically snapshot the linked-device SQLite DB while WhatsApp is connected.
    The snapshot path uses SQLite's online backup API and verifies Supabase readback.
    """
    if interval_seconds is None:
        interval_seconds = SESSION_UPLOAD_INTERVAL_SEC

    if IS_LOCAL_MODE:
        print("[SESSION] Local mode — session uploader not started")
        return

    def loop():
        while True:
            time.sleep(max(60, int(interval_seconds)))
            try:
                if _session_invalidated:
                    log.warning("[SESSION] Periodic backup paused after WhatsApp LoggedOutEv")
                    continue
                if not _session_connected_once:
                    continue
                if not getattr(client, "is_connected", False):
                    continue
                _upload_session_to_bucket(force=False)
            except Exception as e:
                log.exception("[SESSION] uploader loop error: %s", e)

    t = threading.Thread(target=loop, name="session-uploader", daemon=True)
    t.start()
    print(
        f"[SESSION] Background verified SQLite backup started "
        f"(every {interval_seconds}s; connected-only; previous snapshot retained)"
    )
    _install_session_shutdown_hooks()


def _install_session_shutdown_hooks():
    """Force-upload session once on SIGTERM/SIGINT (Render sends SIGTERM on deploy)."""
    import signal
    import atexit

    _shutting_down = {"done": False}

    def _final_upload(signum=None, frame=None):
        if _shutting_down["done"]:
            return
        _shutting_down["done"] = True
        try:
            print("[SESSION] Shutdown hook — forcing session upload…")
            _upload_session_to_bucket(force=True)
        except Exception as e:
            print(f"[SESSION] Shutdown upload failed: {e}")

    # atexit runs on normal exit; signals cover Render deploy / kill
    atexit.register(_final_upload)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev = signal.getsignal(sig)

            def _handler(s, f, _prev=prev):
                _final_upload(s, f)
                # Chain previous handler if it was a callable
                if callable(_prev) and _prev not in (signal.SIG_DFL, signal.SIG_IGN):
                    try:
                        _prev(s, f)
                    except Exception:
                        pass

            signal.signal(sig, _handler)
        except Exception as e:
            print(f"[SESSION] Could not install handler for {sig}: {e}")

def start_self_ping(interval_seconds=600):
    """Optional self-ping (backup). Only useful on Render when RENDER_EXTERNAL_URL is set."""
    import urllib.request
    url = os.environ.get("RENDER_EXTERNAL_URL")
    if not url:
        print("[SELF-PING] RENDER_EXTERNAL_URL not set — skipping self-ping")
        return

    def loop():
        while True:
            time.sleep(interval_seconds)
            try:
                urllib.request.urlopen(url, timeout=10)
                print("[SELF-PING] ok")
            except Exception as e:
                print(f"[SELF-PING] failed: {e}")
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    print(f"[SELF-PING] Started (every {interval_seconds}s) → {url}")


def _send_presence_available(reason: str = "keepalive") -> bool:
    """Best-effort Presence.AVAILABLE signal; not a guarantee against device expiry.

    Returns True when Neonize accepts the send. Safe to call when disconnected.
    """
    global _last_presence_sent_at, _presence_last_attempt_at
    global _presence_success_count, _presence_failure_count, _presence_last_error
    attempted_at = time.time()
    with _presence_state_lock:
        _presence_last_attempt_at = attempted_at
    try:
        client.send_presence(Presence.AVAILABLE)
        with _presence_state_lock:
            _last_presence_sent_at = time.time()
            _presence_success_count += 1
            _presence_last_error = None
        log.info("PRESENCE available sent (%s)", reason)
        print(f"[PRESENCE] available sent ({reason})")
        return True
    except Exception as e:
        with _presence_state_lock:
            _presence_failure_count += 1
            _presence_last_error = type(e).__name__
        log.warning("PRESENCE send failed (%s): %s", reason, e)
        print(f"[PRESENCE] send failed ({reason}): {e}")
        return False


def start_presence_keepalive(hours: float | None = None):
    """Background best-effort activity signal; it cannot guarantee session retention.

    Socket and presence traffic may reduce inactivity, but only WhatsApp controls
    whether a linked device remains authorized. Interval default 6h; 0 disables.
    """
    global _presence_keepalive_started, _presence_keepalive_thread
    global _presence_keepalive_interval_sec, _presence_next_tick_at
    if hours is None:
        hours = PRESENCE_KEEPALIVE_HOURS
    if hours <= 0:
        print("[PRESENCE] Keepalive disabled (PRESENCE_KEEPALIVE_HOURS<=0)")
        return
    # Clamp so a misconfigured env cannot spam WhatsApp
    hours = max(0.5, min(float(hours), 48.0))
    interval_sec = int(hours * 3600)

    with _presence_keepalive_lock:
        if _presence_keepalive_thread is not None and _presence_keepalive_thread.is_alive():
            return
        _presence_keepalive_started = True
        with _presence_state_lock:
            _presence_keepalive_interval_sec = interval_sec
            _presence_next_tick_at = time.time() + interval_sec

        def loop():
            # First tick after one full interval; connect handler sends immediately.
            while True:
                time.sleep(interval_sec)
                tick_at = time.time()
                with _presence_state_lock:
                    global _presence_last_tick_at, _presence_next_tick_at
                    _presence_last_tick_at = tick_at
                    _presence_next_tick_at = tick_at + interval_sec
                try:
                    if bool(getattr(client, "is_connected", False)):
                        _send_presence_available("periodic")
                    else:
                        with _presence_state_lock:
                            global _presence_skipped_disconnected
                            _presence_skipped_disconnected += 1
                        log.warning("PRESENCE periodic skipped: WhatsApp client is disconnected")
                except Exception as e:
                    log.warning("PRESENCE loop error: %s", type(e).__name__)

        thread = threading.Thread(target=loop, name="presence-keepalive", daemon=True)
        _presence_keepalive_thread = thread
        thread.start()
    log.info("PRESENCE keepalive thread started interval_hours=%.1f", hours)
    print(f"[PRESENCE] Keepalive started (every {hours}h / {interval_sec}s)")


def get_presence_keepalive_status() -> dict:
    """Secret-free timer, thread and delivery diagnostics for /sessionstatus."""
    now = time.time()
    with _presence_state_lock:
        thread = _presence_keepalive_thread
        next_tick = _presence_next_tick_at
        last_tick = _presence_last_tick_at
        last_sent = _last_presence_sent_at
        last_attempt = _presence_last_attempt_at
        result = {
            "enabled": PRESENCE_KEEPALIVE_HOURS > 0,
            "interval_hours": PRESENCE_KEEPALIVE_HOURS,
            "started": _presence_keepalive_started,
            "thread_alive": bool(thread and thread.is_alive()),
            "next_tick_in_sec": max(0, int(next_tick - now)) if next_tick else None,
            "last_tick_ago_sec": max(0, int(now - last_tick)) if last_tick else None,
            "last_attempt_ago_sec": max(0, int(now - last_attempt)) if last_attempt else None,
            "last_sent_at": last_sent,
            "last_sent_ago_sec": max(0, round(now - last_sent, 1)) if last_sent else None,
            "success_count": _presence_success_count,
            "failure_count": _presence_failure_count,
            "skipped_disconnected": _presence_skipped_disconnected,
            "last_error": _presence_last_error,
        }
    return result


# Trigger phrases that tell the bot to save something permanently into group_memory.
# Keep Roman Urdu + English forms; match is case-insensitive substring on lowered text.
MEMORY_TRIGGERS = (
    "always remember",
    "remember this",
    "remember that",
    "yaad rakh",
    "yaad rakho",
    "yaad rakhna",
    "yaad kar lo",
    "yaad karlo",
    "permanent note",
    "hamesha yaad",
    "from now on remember",
    "save this permanently",
)


def _extract_memory_note_body(text_content: str) -> str:
    """Pull the durable content out of a 'remember …' message.

    Prefer the quoted body (resume OCR, profile dump, standing rule) over the
    command wrapper ('Always remember @bot'). Falls back to residual user text
    with trigger phrases and @mentions stripped.
    """
    raw = (text_content or "").strip()
    if not raw:
        return ""

    # Prefer explicit [Quoted Message] block when present
    m = re.search(
        r"\[Quoted Message\]:\s*(.+)$",
        raw,
        flags=re.I | re.S,
    )
    if m:
        body = m.group(1).strip()
        # Drop trailing bot self-quotes / part markers that are not the note
        if body and len(body) >= 20:
            return body[:12000]

    # No quote — strip trigger phrases, @mentions, and common command noise
    residual = raw
    residual = re.sub(r"@\d[\d\s]*", " ", residual)
    for trig in MEMORY_TRIGGERS:
        residual = re.sub(re.escape(trig), " ", residual, flags=re.I)
    residual = re.sub(
        r"(?i)\b(always|please|pls|karo|kar lo|karlo|this|that)\b",
        " ",
        residual,
    )
    residual = re.sub(r"\s+", " ", residual).strip(" \t\n\r-–—:|")
    return residual[:12000]


def build_chat_debug_log_text(n: int = 200) -> str:
    n = max(1, min(int(n), 5000))
    rows = (
        supabase.table("chat_history")
        .select("created_at, chat_id, role, sender_id, sender_num, content")
        .order("created_at", desc=True)
        .limit(n)
        .execute()
        .data
        or []
    )
    rows = list(reversed(rows))
    contacts_map, _ = get_contacts_maps()

    lines = [
        f"# last {n} messages (all chats)",
        f"# generated_utc={datetime.now(timezone.utc).isoformat()}",
        "# timestamp | chat_id | role | lid | number | name | message",
    ]
    for row in rows:
        lid = row.get("sender_id") or ""
        number = row.get("sender_num") or ""
        role = row.get("role") or ""
        name = "mojo_agent" if role == "assistant" else (contacts_map.get(lid) or "-")
        msg = (row.get("content") or "").replace("\n", "\\n")
        lines.append(
            f"{row.get('created_at','')} | {row.get('chat_id','')} | {role} | "
            f"{lid} | {number} | {name} | {msg}"
        )
    return "\n".join(lines) + "\n"


def export_chat_log_to_onedrive(n: int = 200) -> str:
    text = build_chat_debug_log_text(n)
    if not file_ops.onedrive_configured():
        path = file_ops.write_text_file(
            text, file_ops.make_timestamped_name(f"wa_chat_log_last{n}")
        )
        return f"⚠️ OneDrive not configured. Log saved locally: {path}"
    try:
        result = file_ops.write_and_upload_text(
            text, filename_prefix=f"wa_chat_log_last{n}"
        )
        return (
            f"✅ Exported last {n} messages → OneDrive/"
            f"{result['folder']}/{result['remote_name']}\n"
            f"{result.get('webUrl') or ''}"
        )
    except Exception as e:
        return f"❌ Export failed: {e}"


BOT_PN = None
BOT_LID = None

# --- GROUP METADATA CACHE ---
GROUP_METADATA_CACHE = {}
GROUP_CACHE_TTL = 300  # Cache expires after 5 minutes (300 seconds)

# --- CONTACTS MAP CACHE ---
CONTACTS_CACHE = {
    "contacts_map": {},
    "reverse_map": {},
    "timestamp": 0
}
CONTACTS_CACHE_TTL = 300  # Cache expires after 5 minutes (300 seconds)

# --- CHAT HISTORY CACHE ---
CHAT_HISTORY_CACHE = {}
LAST_URL_BY_CHAT = {}  # chat_id -> most recent URL seen in that chat
LAST_VOICE_BY_CHAT = {}  # chat_id -> {"transcript": str, "ts": float} for "kya bola" follow-ups
MAX_HISTORY_CACHE = 150  # Matches the max limit in detect_summary_history_limit


def async_update_group_cache(chat_id, group_jid, contacts_map):
    """Fetches group metadata in the background so it doesn't block AI replies."""
    try:
        group_info = client.get_group_info(group_jid)
        active_names = set()
        
        if hasattr(group_info, "Participants"):
            for participant in group_info.Participants:
                p_jid = getattr(participant, "JID", None)
                p_user = _user_of(p_jid)
                
                if p_user:
                    p_name = contacts_map.get(p_user, p_user)
                    active_names.add(p_name)
                    
        # Save to global cache with timestamp
        GROUP_METADATA_CACHE[chat_id] = {
            "names": active_names,
            "timestamp": time.time()
        }
        print(f"[CACHE] Warmed group metadata for {chat_id} ({len(active_names)} members)")
    except Exception as e:
        print(f"[CACHE] Error fetching group metadata for {chat_id}: {e}")

def _user_of(jid_or_str) -> str:
    if not jid_or_str:
        return ""
    if isinstance(jid_or_str, str):
        u = jid_or_str.split("@")[0].strip()
    else:
        u = str(getattr(jid_or_str, "User", getattr(jid_or_str, "user", "")) or "").strip()
    return u.split(":")[0].strip()  # Strips multi-device IDs like :4 or :12

def _server_of(jid_or_str) -> str:
    if not jid_or_str:
        return ""
    if isinstance(jid_or_str, str):
        parts = jid_or_str.split("@", 1)
        return parts[1].strip().lower() if len(parts) > 1 else ""
    return str(getattr(jid_or_str, "Server", getattr(jid_or_str, "server", "")) or "").strip().lower()

def refresh_bot_identities(client):
    """Read the active bot account identity from Neonize's persisted Device record."""
    global BOT_PN, BOT_LID
    try:
        me = client.get_me()
        identity = extract_bot_identities(me)
        # Replace, rather than retain, old values so a future account switch cannot
        # leave a stale phone/LID in memory when the new Device record is incomplete.
        BOT_PN = identity["phone_number"] or None
        BOT_LID = identity["lid"] or None
        log.info(
            "IDENTITY refresh phone_detected=%s lid_detected=%s",
            bool(BOT_PN),
            bool(BOT_LID),
        )
        return bool(BOT_PN)
    except Exception as e:
        BOT_PN = None
        BOT_LID = None
        log.warning("IDENTITY refresh failed: %s", type(e).__name__)
        return False


def verify_bot_account_identity(client, reason: str = "connect") -> bool:
    """Accept the active WhatsApp account only when Neonize identifies its PN."""
    global _session_identity_verified
    detected = refresh_bot_identities(client)
    _session_identity_verified = bool(detected and BOT_PN)
    if _session_identity_verified:
        log.info(
            "IDENTITY verified agent=%s reason=%s phone_detected=true lid_detected=%s",
            WA_AGENT_ID,
            reason,
            bool(BOT_LID),
        )
        return True

    log.critical(
        "IDENTITY unavailable agent=%s reason=%s; session backups are paused",
        WA_AGENT_ID,
        reason,
    )
    _session_owner_alert(
        "⚠️ Mojo connected to WhatsApp, but Neonize could not detect the linked account's phone identity. "
        "Session backups are paused to avoid storing an unidentified account. Check the WhatsApp Device record.",
        key="wa-agent-identity-unavailable",
        cooldown_s=3600,
    )
    return False

def learn_bot_lid_from_message(message, bot_pn):
    """Fallback: Learn LID from outbound traffic."""
    global BOT_LID
    if BOT_LID or not bot_pn:
        return
    try:
        src = message.Info.MessageSource
        is_from_me = getattr(message.Info, "IsFromMe", getattr(message.Info, "fromMe", False))
        
        if is_from_me:
            sender = getattr(src, "Sender", None)
            if _server_of(sender) == "lid":
                BOT_LID = _user_of(sender)
                log.info("IDENTITY learned BOT_LID from own message: %s", BOT_LID)
                return
                
            alt = getattr(src, "SenderAlt", None)
            if _server_of(alt) == "lid":
                BOT_LID = _user_of(alt)
                log.info("IDENTITY learned BOT_LID from SenderAlt: %s", BOT_LID)
    except Exception:
        pass


def _is_own_account_message(client, message) -> bool:
    """Reject outgoing echoes from the linked account by both IsFromMe and PN/LID identity."""
    info = getattr(message, "Info", None)
    if not info:
        return False

    if not BOT_PN or not BOT_LID:
        refresh_bot_identities(client)

    is_own, matched_by = is_message_from_bot_account(info, BOT_PN, BOT_LID)
    if not is_own:
        return False

    # Preserve the legacy LID-learning fallback for protobufs that mark own
    # messages correctly but initially omit the LID from the Device record.
    if matched_by in ("IsFromMe", "fromMe", "from_me"):
        learn_bot_lid_from_message(message, BOT_PN)

    log.info("SELF_MESSAGE_IGNORED matched_by=%s", matched_by or "unknown")
    return True


def is_bot_natively_mentioned(ctx, bot_pn, bot_lid) -> bool:
    """ONLY native WhatsApp @mention via contextInfo.mentionedJID."""
    if not ctx:
        return False
        
    mentioned = getattr(ctx, "mentionedJID", None) or getattr(ctx, "MentionedJID", None)
    if not mentioned:
        return False
        
    bot_ids = {x for x in (bot_pn, bot_lid) if x}
    for raw in mentioned:
        u = _user_of(raw)
        if not u:
            continue
        if u in bot_ids:
            return True
            
        s = str(raw)
        if bot_lid and bot_lid in s:
            return True
        if bot_pn and bot_pn in s and "@lid" not in s:
            if s.startswith(bot_pn + "@") or f"/{bot_pn}" in s:
                return True
                
    return False

def is_quote_of_bot(ctx, bot_pn, bot_lid, bot_jid_user) -> bool:
    if not ctx:
        return False
    bot_ids = {x for x in (bot_pn, bot_lid, bot_jid_user) if x}
    participant = getattr(ctx, "participant", None) or getattr(ctx, "Participant", None)
    if participant:
        u = _user_of(participant)
        if u and u in bot_ids:
            return True
        s = str(participant)
        if any(b and b in s for b in bot_ids):
            return True
    return False

def quoted_matches_recent_bot_reply(chat_id, quoted_text) -> bool:
    q = (quoted_text or "").strip()
    if not q:
        return False
    try:
        rows = (
            supabase.table("chat_history")
            .select("content")
            .eq("chat_id", chat_id)
            .eq("role", "assistant")
            .order("created_at", desc=True)
            .limit(20)
            .execute()
            .data
            or []
        )
        q_norm = " ".join(q.lower().split())
        for row in rows:
            c = " ".join((row.get("content") or "").lower().split())
            if not c:
                continue
            if q_norm in c or c in q_norm:
                return True
    except Exception as e:
        print(f"[REACTION] history match failed: {e}")
    return False

def get_tzinfo(tz_val):
    """Robustly parse IANA strings, numeric float offsets, or fallback to default."""
    if not tz_val:
        return ZoneInfo(DEFAULT_TIMEZONE)
    try:
        # Handle float/int offsets (e.g. 5.0)
        if isinstance(tz_val, (int, float)):
            return timezone(timedelta(hours=tz_val))
        if isinstance(tz_val, str):
            try:
                # Handle string offsets (e.g. "+5", "-8.5")
                offset = float(tz_val)
                return timezone(timedelta(hours=offset))
            except ValueError:
                # Handle IANA strings (e.g. "Asia/Karachi")
                return ZoneInfo(tz_val)
    except Exception:
        pass
    return ZoneInfo(DEFAULT_TIMEZONE)


def get_world_clocks():
    """Calculates exact current times with Daylight Saving Time (DST) 
    for major global regions to prevent LLM time calculation errors."""
    now = datetime.now(timezone.utc)
    zones = {
        "UTC": "UTC",
        "Pakistan (PKT)": "Asia/Karachi",
        "US/Canada Eastern (Toronto/NY - EDT/EST)": "America/Toronto",
        "US/Canada Central (Chicago/Winnipeg)": "America/Chicago",
        "US/Canada Mountain (Denver/Calgary)": "America/Edmonton",
        "US/Canada Pacific (LA/Vancouver)": "America/Vancouver",
        "UK (London - BST/GMT)": "Europe/London",
        "UAE (Dubai)": "Asia/Dubai",
        "Saudi Arabia (Riyadh)": "Asia/Riyadh",
        "India (IST)": "Asia/Kolkata",
    }
    clocks = []
    for name, tz_str in zones.items():
        try:
            tz_time = now.astimezone(ZoneInfo(tz_str))
            clocks.append(f"- {name}: {tz_time.strftime('%A, %I:%M %p')}")
        except Exception:
            pass
    return "\n".join(clocks)


# NOTE: voice transcripts are normalized by voice_pipeline.understand_voice()
# (Whisper -> one LLM JSON call). The old transliterate_to_roman_if_needed() was
# removed: it ran on the saturated main model and silently returned the original
# Devanagari on 429s (seen in prod logs).


def upsert_contact(sender_id, push_name, sender_num=None):
    if not push_name:
        return
    try:
        data = {
            "sender_id": sender_id,
            "display_name": push_name,
        }
        if sender_num:
            data["sender_num"] = sender_num
            
        supabase.table("contacts").upsert(data).execute()
        # Proactively inject into the cache so the bot knows their name instantly
        if CONTACTS_CACHE["timestamp"] > 0: 
            CONTACTS_CACHE["contacts_map"][sender_id] = push_name
            CONTACTS_CACHE["reverse_map"][push_name.lower()] = sender_id
    except Exception as e:
        log.error(f"Error upserting contact: {e}")


def get_contacts_maps():
    """Fetches contacts with a TTL cache to heavily cut down Supabase reads."""
    global CONTACTS_CACHE
    
    # 1. Return from cache if it's still fresh
    if time.time() - CONTACTS_CACHE["timestamp"] < CONTACTS_CACHE_TTL:
        return CONTACTS_CACHE["contacts_map"], CONTACTS_CACHE["reverse_map"]

    # 2. Otherwise, fetch from Supabase
    try:
        response = supabase.table("contacts").select("sender_id, display_name, nickname, sender_num").execute()
        contacts_map = {}
        reverse_map = {}
        
        for row in response.data:
            s_id = row["sender_id"]
            name = row.get("nickname") or row.get("display_name") or s_id
            contacts_map[s_id] = name
            
            for display in (row.get("display_name"), row.get("nickname")):
                if display:
                    reverse_map[display.lower()] = s_id
        
        # 3. Update the global cache
        CONTACTS_CACHE["contacts_map"] = contacts_map
        CONTACTS_CACHE["reverse_map"] = reverse_map
        CONTACTS_CACHE["timestamp"] = time.time()
        
        print(f"[CACHE] Warmed contacts map cache ({len(contacts_map)} contacts)")
        return contacts_map, reverse_map

    except Exception as e:
        log.error(f"Error fetching contacts maps: {e}")
        # Graceful fallback: Use stale cache if the DB read fails
        if CONTACTS_CACHE["contacts_map"]:
            print("[CACHE] Returning stale contacts due to fetch error.")
            return CONTACTS_CACHE["contacts_map"], CONTACTS_CACHE["reverse_map"]
        return {}, {}


def _strip_self_mentions(text: str) -> str:
    """The model often echoes the '@<bot-id>' it saw in the user's message; resolve_mentions
    then turns it into a real tag of the BOT ITSELF (prod 2026-10-12: replies opened with
    '@73109738680505'). The reply already quotes the asker, so drop any self-mention."""
    if not text:
        return text
    ids = [x for x in (BOT_PN, BOT_LID) if x]
    for i in ids:
        text = re.sub(rf"(?<!\w)@{re.escape(str(i))}\b[ \t]*[,:]?[ \t]*", "", text)
    text = re.sub(r"(?i)(?<!\w)@(?:ai ?mojo|mojo)\b[ \t]*[,:]?[ \t]*", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).lstrip("\n")


def resolve_mentions(text, reverse_map_or_tuple):
    """Swap @Name for @<number> so WhatsApp's mention parser picks it up.
    Robustly accepts either a reverse_map dict or the full (contacts_map, reverse_map) tuple."""
    if not text:
        return text

    # Handle case where get_contacts_maps() tuple was passed directly
    if isinstance(reverse_map_or_tuple, tuple):
        reverse_map = reverse_map_or_tuple[1] if len(reverse_map_or_tuple) > 1 else {}
    elif isinstance(reverse_map_or_tuple, dict):
        reverse_map = reverse_map_or_tuple
    else:
        return text

    try:
        for name in sorted(reverse_map.keys(), key=len, reverse=True):
            pattern = re.compile(re.escape("@" + name), re.IGNORECASE)
            text = pattern.sub(f"@{reverse_map[name]}", text)
    except Exception as e:
        log.error(f"Error resolving mentions: {e}")

    return text


# Substring "permanent note" falsely fired on capability lists that say
# "permanent notes" inside a quoted bot reply. Word-boundary match on the LIVE
# command line only + send/forward guard fixes that race.
_MEMORY_TRIGGER_RE = re.compile(
    r"(?i)\b(?:"
    + "|".join(re.escape(t) for t in MEMORY_TRIGGERS)
    + r")\b"
)
_SEND_FORWARD_CMD_RE = re.compile(
    r"(?i)^\s*(send|forward|bhej|bhejo|bhej\s*do|bhej\s*dena|forward\s*karo|"
    r"send\s*karo|send\s*this|forward\s*this|msg\s+word\s+to\s+word)"
    r".{0,120}?(?:to|ko)\s*[\+@]?\d"
)


def _rag_notes_changed(chat_id):
    """Keep the semantic index in step with group_memory (debounced, background, never raises)."""
    try:
        import knowledge_rag as _kr
        _kr.sync_chat_notes_async(chat_id)
    except Exception:
        pass


def _rag_remember_doc(chat_id, filename, *, text=None, path=None, mime=None):
    """Cache the document so 'save this to knowledge' works later (extraction runs off-thread)."""
    try:
        import knowledge_rag as _kr
        import threading as _th
        _th.Thread(
            target=_kr.remember_document, args=(chat_id, filename),
            kwargs={"text": text, "local_path": path, "mime": mime}, daemon=True,
        ).start()
    except Exception:
        pass


def maybe_save_memory(chat_id, sender_id, text_content):
    """Keyword version: if the message contains a memory trigger, extract the
    durable body (prefer quoted content) and store it in group_memory.

    Previously this dumped the entire command wrapper + @mention + quote blob,
    which produced useless notes like 'Always remember @bot\\n\\n[Quoted…]' and
    also raced the agent save_memory tool into saving a 1-line stub.

    Guard: bare substring of "permanent note" matched capability text
    "permanent notes" when the user said "Send this to +92…" quoting a bot
    capability list. Triggers are now word-boundary matched on the LIVE
    command line only (before [Quoted Message]); send/forward commands skip.
    """
    raw = text_content or ""
    live = raw
    q_idx = raw.lower().find("[quoted message]")
    if q_idx >= 0:
        live = raw[:q_idx]
    if _SEND_FORWARD_CMD_RE.search(live):
        log.info("MEMORY_SKIP send/forward command — not a memory write")
        return
    if not _MEMORY_TRIGGER_RE.search(live):
        return
    note = _extract_memory_note_body(text_content)
    if not note or len(note) < 8:
        log.info("MEMORY_SKIP empty/too-short after extract from %r", (text_content or "")[:120])
        return
    try:
        supabase.table("group_memory").insert({
            "chat_id": chat_id,
            "sender_id": sender_id,
            "note": note,
        }).execute()
        log.info("MEMORY_SAVED chars=%d preview=%r", len(note), note[:160])
        _rag_notes_changed(chat_id)
    except Exception as e:
        log.error(f"Error saving memory: {e}")


def maybe_save_memory_smart(chat_id, sender_id, text_content):
    """Optional upgrade: asks the LLM itself whether this message just set a durable
    rule, correction, or fact about a person — catches things like "no more jokes,
    izzat se baat karo" which the keyword version above would miss entirely, since it
    never says "remember". Costs one extra Groq call per bot-directed message.
    To use: swap the call to maybe_save_memory(...) for this one in Logic 2 below."""
    try:
        classification = client_ai.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": (
                    "Reply with ONLY the fact/rule in one short sentence if this message "
                    "sets a standing instruction, correction, or a fact about a specific "
                    "person (name, relationship, preference). Otherwise reply with exactly: NONE"
                )},
                {"role": "user", "content": text_content}
            ],
            temperature=0
        ).choices[0].message.content.strip()

        if classification and classification.upper() != "NONE":
            supabase.table("group_memory").insert({
                "chat_id": chat_id,
                "sender_id": sender_id,
                "note": classification
            }).execute()
            log.info("MEMORY_SAVED_SMART %r", classification)
            _rag_notes_changed(chat_id)
    except Exception as e:
        log.error(f"Error in smart memory save: {e}")


def get_group_memory(chat_id):
    """All permanent notes/rules for this chat — fetched in full every time, never
    truncated the way chat_history is."""
    try:
        response = supabase.table("group_memory").select("note").eq("chat_id", chat_id).execute()
        return [row["note"] for row in response.data]
    except Exception as e:
        log.error(f"Error fetching group memory: {e}")
        return []


def get_media_kind(message):
    try:
        msg_obj = message.Message
        if msg_obj.imageMessage and (msg_obj.imageMessage.mimetype or msg_obj.imageMessage.URL):
            return "image"
        if msg_obj.videoMessage and (msg_obj.videoMessage.mimetype or msg_obj.videoMessage.URL):
            if getattr(msg_obj.videoMessage, "gifPlayback", False):
                return "gif"
            return "video"
        if msg_obj.audioMessage and (
            msg_obj.audioMessage.mimetype
            or getattr(msg_obj.audioMessage, "URL", None)
            or getattr(msg_obj.audioMessage, "url", None)
            or getattr(msg_obj.audioMessage, "directPath", None)
            or getattr(msg_obj.audioMessage, "mediaKey", None)
        ):
            return "audio"
        # Documents: mimetype OR fileName/title is enough
        doc = getattr(msg_obj, "documentMessage", None)
        if doc and (
            getattr(doc, "mimetype", None)
            or getattr(doc, "fileName", None)
            or getattr(doc, "title", None)
            or getattr(doc, "URL", None)
        ):
            return "document"
        sticker = getattr(msg_obj, "stickerMessage", None)
        if sticker and (
            getattr(sticker, "mimetype", None)
            or getattr(sticker, "URL", None)
            or getattr(sticker, "directPath", None)
            or getattr(sticker, "mediaKey", None)
        ):
            return "sticker"
    except AttributeError:
        pass
    return None

def _submsg_has_content(sub_msg, msg_type: str) -> bool:
    """True only if this protobuf sub-message is the one that was actually sent.

    Neonize leaves empty default objects on every Message field (truthy in Python).
    Without this guard, empty extendedTextMessage.contextInfo shadows the real
    contextInfo on audioMessage — which is exactly why voice-note replies logged
    quotedMessage=True but quoted='' / stanzaId=''.
    """
    if sub_msg is None:
        return False
    if msg_type == "extendedTextMessage":
        return bool(
            getattr(sub_msg, "text", None)
            or getattr(sub_msg, "Text", None)
        )
    if msg_type in ("imageMessage", "videoMessage", "documentMessage"):
        return bool(
            getattr(sub_msg, "mimetype", None)
            or getattr(sub_msg, "URL", None)
            or getattr(sub_msg, "url", None)
            or getattr(sub_msg, "directPath", None)
            or getattr(sub_msg, "mediaKey", None)
            or getattr(sub_msg, "caption", None)
            or getattr(sub_msg, "Caption", None)
            or getattr(sub_msg, "fileName", None)
            or getattr(sub_msg, "title", None)
        )
    if msg_type == "audioMessage":
        return bool(
            getattr(sub_msg, "mimetype", None)
            or getattr(sub_msg, "URL", None)
            or getattr(sub_msg, "url", None)
            or getattr(sub_msg, "directPath", None)
            or getattr(sub_msg, "mediaKey", None)
        )
    if msg_type == "stickerMessage":
        return bool(
            getattr(sub_msg, "mimetype", None)
            or getattr(sub_msg, "URL", None)
            or getattr(sub_msg, "url", None)
            or getattr(sub_msg, "directPath", None)
            or getattr(sub_msg, "mediaKey", None)
        )
    return False


def _ctx_has_real_quote_or_mention(ctx) -> bool:
    """Reject empty protobuf stubs: require a real stanzaId, mention list, or
    quoted payload that actually carries text/media fields."""
    if ctx is None:
        return False
    sid = (
        getattr(ctx, "stanzaId", None)
        or getattr(ctx, "StanzaID", None)
        or getattr(ctx, "stanzaID", None)
    )
    if isinstance(sid, (bytes, bytearray)):
        sid = sid.decode("utf-8", errors="ignore")
    if isinstance(sid, str) and sid.strip():
        return True
    mj = getattr(ctx, "mentionedJID", None) or getattr(ctx, "MentionedJID", None)
    if mj:
        try:
            if len(mj) > 0:
                return True
        except Exception:
            pass
    quoted = getattr(ctx, "quotedMessage", None) or getattr(ctx, "QuotedMessage", None)
    if quoted is None:
        return False
    # quotedMessage object alone is not enough — it must have content
    return _quoted_msg_has_content(quoted)


def _quoted_msg_has_content(quoted) -> bool:
    """True only if a quotedMessage proto actually carries text/media (neonize hands back truthy
    empty stubs on every field)."""
    if quoted is None:
        return False
    if _safe_str_attr(quoted, "conversation", "Conversation"):
        return True
    q_ext = getattr(quoted, "extendedTextMessage", None) or getattr(quoted, "ExtendedTextMessage", None)
    if q_ext and _safe_str_attr(q_ext, "text", "Text"):
        return True
    for kind in (
        "imageMessage", "ImageMessage",
        "videoMessage", "VideoMessage",
        "documentMessage", "DocumentMessage",
        "audioMessage", "AudioMessage",
        "stickerMessage", "StickerMessage",
    ):
        q_media = getattr(quoted, kind, None)
        if q_media is None:
            continue
        if (
            getattr(q_media, "mimetype", None)
            or getattr(q_media, "URL", None)
            or getattr(q_media, "url", None)
            or getattr(q_media, "directPath", None)
            or getattr(q_media, "mediaKey", None)
            or getattr(q_media, "caption", None)
            or getattr(q_media, "Caption", None)
        ):
            return True
    return False


def _ctx_has_real_quote(ctx) -> bool:
    """Protobuf field-presence for 'this message QUOTES something'. A mention-only contextInfo
    (the @bot tag) still carries an empty quotedMessage stub that is truthy in Python — prod log
    2026-10-17 10:00: has_quote=True with stanzaId='' and quoted=''. Require a real stanzaId or a
    quoted payload with content."""
    if ctx is None:
        return False
    sid = (
        getattr(ctx, "stanzaId", None)
        or getattr(ctx, "StanzaID", None)
        or getattr(ctx, "stanzaID", None)
    )
    if isinstance(sid, (bytes, bytearray)):
        sid = sid.decode("utf-8", errors="ignore")
    if isinstance(sid, str) and sid.strip():
        return True
    return _quoted_msg_has_content(
        getattr(ctx, "quotedMessage", None) or getattr(ctx, "QuotedMessage", None)
    )


def get_context_info(msg_obj):
    """Find the real contextInfo on whichever message type is actually populated.

    Critical: neonize leaves empty default protobuf objects on every Message
    field. Those objects are truthy in Python, so we must gate on concrete
    content (text/mimetype/URL/…) before reading contextInfo — otherwise an
    empty extendedTextMessage.contextInfo shadows the real quote on
    audioMessage (voice-note replies looked like has_quote but quoted='').
    """
    if not msg_obj:
        return None
    for msg_type in (
        "extendedTextMessage",
        "imageMessage",
        "videoMessage",
        "documentMessage",
        "audioMessage",
        "stickerMessage",
    ):
        sub_msg = getattr(msg_obj, msg_type, None)
        if not _submsg_has_content(sub_msg, msg_type):
            continue
        for attr in ("contextInfo", "ContextInfo", "context_info"):
            ctx = getattr(sub_msg, attr, None)
            if not ctx:
                continue
            if _ctx_has_real_quote_or_mention(ctx):
                try:
                    log.info("CONTEXT_INFO source=%s", msg_type)
                except Exception:
                    pass
                return ctx
    return None

def detect_summary_history_limit(text):
    """If text is asking for a summary, figure out how many messages to pull in.
    Tightened from a bare \\d+ match — which grabbed ANY number in the message,
    e.g. an order number or a year — to only numbers actually tied to a message
    count: "last 80 messages", "80 msgs", "past 30", etc.
    Returns None if this isn't a summary request at all, so callers can tell
    'not a summary' apart from 'summary with no number given'."""
    lowered = text.lower()
    if not any(word in lowered for word in ("summarize", "summary", "recap")):
        return None

    match = (re.search(r'(\d+)\s*(?:msgs?|messages?)\b', lowered)
             or re.search(r'\b(?:last|past|previous)\s+(\d+)\b', lowered))

    if match:
        requested = int(match.group(1))
        # Cap at 150 so "summarize the last 1000 messages" can't blow up the prompt.
        return min(requested + 5, 150)  # +5 so the request message itself is included
    return 50  # asked to summarize, no number given — a reasonable default


def fetch_chat_history(chat_id, history_limit):
    """Fetches history from RAM if available, otherwise warms the cache from Supabase."""
    global CHAT_HISTORY_CACHE
    
    # 1. Warm up the cache with the maximum possible context window (150 msgs)
    if chat_id not in CHAT_HISTORY_CACHE:
        try:
            response = supabase.table("chat_history") \
                .select("*") \
                .eq("chat_id", chat_id) \
                .order("created_at", desc=True) \
                .limit(MAX_HISTORY_CACHE) \
                .execute()
            # Store chronologically in RAM
            CHAT_HISTORY_CACHE[chat_id] = response.data[::-1] 
            print(f"[CACHE] Warmed chat history for {chat_id} ({len(response.data)} msgs)")
        except Exception as e:
            log.error(f"Error fetching history for cache: {e}")
            return []
            
    # 2. Return exactly what the AI asked for from the end of the list
    return CHAT_HISTORY_CACHE[chat_id][-history_limit:]


def insert_chat_message(chat_id, sender_id, role, content, sender_num=None):
    """Saves a message to Supabase and instantly injects it into the RAM cache."""
    global CHAT_HISTORY_CACHE
    
    data = {
        "chat_id": chat_id,
        "sender_id": sender_id,
        "role": role,
        "content": content
    }
    if sender_num:
        data["sender_num"] = sender_num
        
    try:
        # Write to DB and grab the exact timestamp it generated
        response = supabase.table("chat_history").insert(data).execute()
        inserted_row = response.data[0] if response.data else data
        
        # Fallback timestamp if the DB return payload is empty
        if "created_at" not in inserted_row:
            inserted_row["created_at"] = datetime.now(timezone.utc).isoformat()
        
        # Proactively inject into the cache so the next read is instant
        if chat_id in CHAT_HISTORY_CACHE:
            CHAT_HISTORY_CACHE[chat_id].append(inserted_row)
            
            # Prune memory to prevent leaks in long-running chats
            if len(CHAT_HISTORY_CACHE[chat_id]) > MAX_HISTORY_CACHE:
                CHAT_HISTORY_CACHE[chat_id].pop(0)
                
    except Exception as e:
        log.error(f"Error saving message: {e}")


def _guess_doc_meta(doc_msg, tmp_path):
    mime = (getattr(doc_msg, "mimetype", None) or "").strip().lower()
    name = (
        getattr(doc_msg, "fileName", None)
        or getattr(doc_msg, "title", None)
        or os.path.basename(tmp_path)
        or "file"
    )
    ext = os.path.splitext(name)[1].lower()

    if not mime or mime in ("application/octet-stream", "application/zip"):
        mime = {
            ".txt": "text/plain",
            ".md": "text/markdown",
            ".csv": "text/csv",
            ".json": "application/json",
            ".pdf": "application/pdf",
            ".doc": "application/msword",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xls": "application/vnd.ms-excel",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".ppt": "application/vnd.ms-powerpoint",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        }.get(ext, mime or "application/octet-stream")
    return mime, name, ext

def _file_magic_kind(path: str) -> str:
    """Return 'pdf' | 'zip_ooxml' | 'ole' | 'text' | 'unknown' from bytes."""
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except Exception:
        return "unknown"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK"):  # zip → xlsx/docx/pptx
        return "zip_ooxml"
    if head.startswith(b"\xd0\xcf\x11\xe0"):  # old .doc/.xls/.ppt
        return "ole"
    # rough text
    try:
        head.decode("utf-8")
        return "text"
    except Exception:
        return "unknown"


def _extract_xlsx_smart(path: str, max_chars: int = 60000) -> str:
    """
    Excel → compact text optimised for Q&A (distinct clusters, buildings, etc.).

    For each sheet:
      1. Detect header row
      2. Collect ALL unique non-empty values per column (capped)
      3. Prioritise columns that look like cluster/building/project/tower
      4. Include a small sample of data rows for context

    This avoids the old 200-row dump that missed most inventory rows and
    caused Groq 413 Payload Too Large on large Damac-style workbooks.
    """
    from openpyxl import load_workbook
    from collections import OrderedDict

    # Columns whose unique values answer "list all clusters / buildings / towers"
    PRIORITY_COL_HINTS = (
        "cluster", "building", "project", "tower", "community", "phase",
        "lagoon", "master project", "master_project", "sub project",
        "subproject", "unit type", "unit_type", "typology", "wing",
        "block", "zone", "sector", "neighbourhood", "neighborhood",
        "villa", "apartment", "residence", "name",
    )

    wb = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []

    try:
        for sheet in wb.worksheets:
            # Materialise non-empty rows (string cells only) with a hard safety cap
            rows: list[tuple] = []
            for i, row in enumerate(sheet.iter_rows(values_only=True)):
                if i >= 25000:  # safety — extreme sheets
                    break
                vals = tuple("" if v is None else str(v).strip() for v in row)
                if any(vals):
                    rows.append(vals)
            if not rows:
                parts.append(f"## Sheet: {sheet.title}\n(empty)")
                continue

            # Header = first row that has ≥2 non-empty cells and looks like labels
            header = rows[0]
            data_rows = rows[1:] if len(rows) > 1 else []

            # Normalise header labels
            headers = []
            for idx, h in enumerate(header):
                label = (h or "").strip() or f"Col{idx + 1}"
                headers.append(label)

            # Collect unique values per column
            uniques: list[OrderedDict] = [OrderedDict() for _ in headers]
            for r in data_rows:
                for c, cell in enumerate(r):
                    if c >= len(uniques):
                        break
                    if not cell:
                        continue
                    # Cap individual value length
                    val = cell if len(cell) <= 120 else cell[:117] + "…"
                    if val not in uniques[c] and len(uniques[c]) < 800:
                        uniques[c][val] = None

            # Rank columns: priority name match first, then by cardinality (more uniques = more useful for "list all")
            def col_score(ci: int) -> tuple:
                name_l = headers[ci].lower()
                pri = 0
                for hint in PRIORITY_COL_HINTS:
                    if hint in name_l:
                        pri = 1
                        break
                n_unique = len(uniques[ci])
                # Prefer moderate-high cardinality (not a single constant, not every-row-unique IDs)
                useful = 1 if 2 <= n_unique <= 500 else 0
                return (pri, useful, n_unique)

            order = sorted(range(len(headers)), key=col_score, reverse=True)

            sheet_lines = [
                f"## Sheet: {sheet.title}",
                f"Rows (data): {len(data_rows)} | Columns: {len(headers)}",
                "Headers: " + " | ".join(headers),
            ]

            # Emit distinct-value lists for the most useful columns first
            emitted = 0
            for ci in order:
                n = len(uniques[ci])
                if n == 0:
                    continue
                # Skip pure ID columns with huge cardinality (unit numbers etc.)
                name_l = headers[ci].lower()
                if n > 400 and not any(h in name_l for h in PRIORITY_COL_HINTS):
                    continue
                vals_list = list(uniques[ci].keys())
                # Sort for stable readable output
                try:
                    vals_list = sorted(vals_list, key=lambda s: s.lower())
                except Exception:
                    pass
                sheet_lines.append(
                    f"\n### Distinct values in column [{headers[ci]}] ({n} unique):"
                )
                for v in vals_list:
                    sheet_lines.append(f"- {v}")
                emitted += 1
                if emitted >= 12:  # enough columns for Q&A
                    break

            # Sample rows for context (head + tail)
            sample_n = min(25, len(data_rows))
            if sample_n:
                sheet_lines.append("\n### Sample rows (tab-separated):")
                sheet_lines.append("\t".join(headers))
                for r in data_rows[:sample_n]:
                    # pad/truncate to header width
                    cells = list(r) + [""] * max(0, len(headers) - len(r))
                    sheet_lines.append("\t".join(cells[: len(headers)]))
                if len(data_rows) > sample_n:
                    sheet_lines.append(
                        f"…[{len(data_rows) - sample_n} more data rows not shown; "
                        "use the Distinct values lists above for complete cluster/building lists]…"
                    )

            parts.append("\n".join(sheet_lines))
    finally:
        wb.close()

    text = "\n\n".join(parts).strip()
    if len(text) > max_chars:
        # Prefer keeping distinct-value sections; cut sample rows first by hard slice
        text = text[:max_chars] + "\n\n…[xlsx extract truncated at char limit]…"
    return text


def _extract_pdf_text(path: str, max_chars: int = 60000) -> str:
    """Plain-text extract via pypdf. Empty when the PDF is image-only / unreadable."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            parts.append(t.strip())
    text = "\n\n".join(parts).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n…[truncated]…"
    return text


def extract_document_text(tmp_path, mime, ext, max_chars=60000) -> str:
    """Return plain text from common document types. Raises on hard failure."""
    path = tmp_path
    text = ""

    # --- plain text family ---
    if (
        mime.startswith("text/")
        or mime in ("application/json", "application/xml")
        or ext in (".txt", ".md", ".csv", ".json", ".log")
    ):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

    # --- Word (.docx) ---
    elif ext == ".docx" or "wordprocessingml" in mime:
        from docx import Document
        doc = Document(path)
        parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        # tables
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)

    # --- Excel (.xlsx) ---
    # Inventory/sales sheets can be 1k–20k rows. Dumping raw rows hits 413 and
    # misses distinct clusters/buildings. Prefer: headers + full unique values
    # per categorical column + small row sample.
    elif ext == ".xlsx" or "spreadsheetml" in mime:
        if _file_magic_kind(path) != "zip_ooxml":
            raise ValueError(
                "File is not a real .xlsx (content is not an Excel package). "
                "Open it in Excel and Save As .xlsx, or send PDF/CSV."
            )
        text = _extract_xlsx_smart(path, max_chars=max_chars)

    # --- PowerPoint (.pptx) ---
    elif ext == ".pptx" or "presentationml" in mime:
        from pptx import Presentation
        prs = Presentation(path)
        parts = []
        for i, slide in enumerate(prs.slides, 1):
            parts.append(f"## Slide {i}")
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text and shape.text.strip():
                    parts.append(shape.text.strip())
        text = "\n".join(parts)

    # --- PDF text extract (Gemini vision is preferred; this is the fallback) ---
    elif ext == ".pdf" or mime == "application/pdf":
        text = _extract_pdf_text(path, max_chars=max_chars)

    # --- legacy .doc / .xls / .ppt ---
    elif ext in (".doc", ".xls", ".ppt"):
        raise ValueError(
            f"Legacy format {ext} is not supported. "
            "Please re-save as .docx / .xlsx / .pptx or PDF."
        )

    else:
        raise ValueError(f"Unsupported document type: {name_safe(ext, mime)}")

    text = (text or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n…[truncated]…"
    return text


def name_safe(ext, mime):
    return f"{ext or '?'} ({mime or 'unknown'})"


def handle_media_message(message, media_kind, chat_id, sender_id, text_content="", target_media_msg=None, msg_time=None, history_limit=20, is_reaction_to_bot=False, sender_num=None):
    
    # --- ADMIN FEATURE FLAG CHECKS (FRIENDLY REJECTION) ---
    chat_has_any_feature = admin_commands.has_any_feature_enabled(chat_id)

    if media_kind == "document" and not admin_commands.is_feature_enabled(chat_id, "documents"):
        log.info(f"FEATURE_OFF documents disabled for {chat_id}")
        return "📄 Document reading is currently turned off for this chat." if chat_has_any_feature else None
            
    if media_kind in ("video", "gif") and not admin_commands.is_feature_enabled(chat_id, "videos"):
        log.info(f"FEATURE_OFF videos disabled for {chat_id}")
        return "🎥 Video processing is currently turned off for this chat." if chat_has_any_feature else None

    if media_kind in ("image", "sticker", "user_created_sticker") and not admin_commands.is_feature_enabled(chat_id, "images"):
        log.info(f"FEATURE_OFF images disabled for {chat_id}")
        return "🖼️ Image processing is currently turned off for this chat." if chat_has_any_feature else None

    if media_kind in ("audio", "ptt") and not admin_commands.is_feature_enabled(chat_id, "audio"):
        log.info(f"FEATURE_OFF audio disabled for {chat_id}")
        return bot_voice.say("voice_off", "ur") if chat_has_any_feature else None


    # --- MEDIA DOWNLOAD & PROCESSING ---
    if media_kind == "document":
        # Get the real file extension before creating the temp file
        doc_src = (
            target_media_msg.documentMessage
            if target_media_msg and getattr(target_media_msg, "documentMessage", None)
            else getattr(message.Message, "documentMessage", None)
        )
        orig_name = getattr(doc_src, "fileName", None) or getattr(doc_src, "title", None) or "file.pdf"
        _, ext = os.path.splitext(orig_name)
        suffix = ext.lower() if ext else ".pdf"
    else:
        # Standard media mappings
        suffix = {
            "image": ".jpg", 
            "video": ".mp4", 
            "gif": ".mp4",
            "audio": ".ogg", 
            "ptt": ".ogg", 
            "sticker": ".webp",
            "user_created_sticker": ".webp"
        }.get(media_kind, ".bin")
        
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
        
        msg_to_download = target_media_msg if target_media_msg else message.Message
        client.download_any(msg_to_download, path=tmp_path)


        if media_kind == "document":
            if not admin_commands.is_feature_enabled(chat_id, "documents"):
                log.info(f"FEATURE_OFF documents disabled for {chat_id}")
                return (
                    "📄 Document reading is currently turned off for this chat."
                    if admin_commands.has_any_feature_enabled(chat_id)
                    else None
                )

            doc_src = (
                target_media_msg.documentMessage
                if target_media_msg and getattr(target_media_msg, "documentMessage", None)
                else message.Message.documentMessage
            )

            mime, filename, ext = _guess_doc_meta(doc_src, tmp_path)
            magic = _file_magic_kind(tmp_path)
            log.info("DOC name=%r ext=%r mime=%r magic=%s", filename, ext, mime, magic)

            # Filename/extension lied — content is actually PDF
            if magic == "pdf":
                ext = ".pdf"
                mime = "application/pdf"

            # --- PDF → Gemini, then pypdf text fallback ---
            if magic == "pdf" or ext == ".pdf" or mime == "application/pdf":
                with open(tmp_path, "rb") as f:
                    media_b64 = base64.b64encode(f.read()).decode("utf-8")
                user_prompt = (
                    text_content.strip()
                    if text_content and text_content.strip()
                    else f"Summarize or explain this PDF ({filename})."
                )
                # The user's saved resume/profile lives in PERMANENT NOTES. The old one-shot call never
                # saw it, so "using my experience, skills, resume u have" got generic answers (prod
                # 2026-10-17 09:53). Let the LLM decide how to use it; no keyword routing.
                _rag_remember_doc(chat_id, filename, path=tmp_path, mime="application/pdf")
                try:
                    from agent_loop import build_memory_block
                    _pdf_mem = build_memory_block(chat_id, budget=6000, per_profile=4000)
                except Exception:
                    _pdf_mem = ""
                _pdf_system = (
                    "You are Mojo, a WhatsApp assistant. The user attached a PDF; answer from its content.\n"
                    "Follow the requested count, length and format EXACTLY (e.g. '20 questions with 2-line "
                    "answers' means 20 items, each answer 2 lines). Be WhatsApp-short only when no size is "
                    "requested.\n"
                    "If the request refers to the user's own experience/skills/resume/profile, ground every "
                    "answer in the notes below and never invent employers, dates or skills. If no such notes "
                    "are provided, say once that you don't have their resume saved, then answer generically.\n"
                    "Formatting: WhatsApp-native *bold* _italic_ only; no ** or # headers.\n"
                    "Reply in the language the user wrote in (Roman Urdu stays Roman Urdu).\n\n"
                    + (_pdf_mem or "NOTES: (none saved for this chat)")
                )
                _pdf_messages = [
                    {"role": "system", "content": _pdf_system},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:application/pdf;base64,{media_b64}"}},
                        ],
                    },
                ]
                gemini_err = None
                for _pdf_attempt in range(2):
                    try:
                        from agent_loop import gemini_vision_complete
                        _pdf_answer = gemini_vision_complete(_pdf_messages, max_tokens=8192)
                        if _pdf_answer:
                            return _pdf_answer
                        raise RuntimeError("empty Gemini PDF answer")
                    except Exception as e:
                        gemini_err = e
                        err_s = str(e).lower()
                        retryable = any(x in err_s for x in ("503", "429", "unavailable", "high demand", "empty"))
                        if retryable and _pdf_attempt == 0:
                            log.warning("PDF_GEMINI_RETRY %s", e)
                            time.sleep(1.5)
                            continue
                        break
                log.error("PDF_GEMINI_ERROR %s", gemini_err)
                # Fallback: extract text with pypdf and continue via run_agent
                try:
                    body = _extract_pdf_text(tmp_path, max_chars=60000)
                except Exception as e2:
                    log.error("PDF_TEXT_FALLBACK_ERROR %s", e2)
                    body = ""
                if body:
                    context_str = (
                        f"[Document: {filename}]\n{body}"
                        if not (text_content and text_content.strip())
                        else f"User said: {text_content}\n\n[Document: {filename}]\n{body}"
                    )
                    insert_chat_message(chat_id, "document_text", "user", context_str)
                    if admin_commands.is_feature_enabled(chat_id, "ai_chat") or admin_commands.is_feature_enabled(chat_id, "reminders"):
                        from agent_loop import run_agent
                        is_group = "g.us" in (chat_id or "")
                        return run_agent(
                            chat_id=chat_id,
                            sender_id=sender_id,
                            sender_num=sender_num,
                            history_limit=history_limit,
                            is_group=is_group,
                            msg_time=msg_time,
                            extra_user_note=context_str,
                        )
                    return (
                        f"📄 Read `{filename}` ({len(body)} chars). "
                        "AI chat is off for this chat."
                    )
                return "📄 Couldn't read that PDF right now. Try again or paste the text."

            # Named like Office but bytes are not OOXML/text
            if magic not in ("zip_ooxml", "text") and ext in (".xlsx", ".docx", ".pptx"):
                return (
                    f"📄 `{filename}` is named like Office, but the file content is not "
                    f"(detected: {magic}). Re-export from Excel/Word as real .xlsx/.docx, "
                    "or send a real PDF."
                )

            # --- Office + text: extract → normal chat LLM ---
            try:
                body = extract_document_text(tmp_path, mime, ext)
            except Exception as e:
                log.error("DOC_EXTRACT_ERROR %s: %s", filename, e)
                return (
                    f"📄 Got `{filename}`, but couldn't read it ({e}). "
                    "Try PDF, DOCX, XLSX, PPTX, or TXT."
                )

            if body:
                _rag_remember_doc(chat_id, filename, text=body, mime=mime)
                context_str = (
                    f"[Document: {filename}]\n{body}"
                    if not (text_content and text_content.strip())
                    else f"User said: {text_content}\n\n[Document: {filename}]\n{body}"
                )
                insert_chat_message(chat_id, "document_text", "user", context_str)
                if admin_commands.is_feature_enabled(chat_id, "ai_chat") or admin_commands.is_feature_enabled(chat_id, "reminders"):
                    from agent_loop import run_agent
                    is_group = "g.us" in (chat_id or "")
                    return run_agent(
                        chat_id=chat_id,
                        sender_id=sender_id,
                        sender_num=sender_num,
                        history_limit=history_limit,
                        is_group=is_group,
                        msg_time=msg_time,
                        extra_user_note=context_str,
                    )
                return (
                    f"📄 Read `{filename}` ({len(body)} chars). "
                    "AI chat is off for this chat."
                )

            return (
                f"📄 Received `{filename}` ({mime}). "
                "Supported: TXT, CSV, JSON, MD, PDF, DOCX, XLSX, PPTX."
            )


        # A. Voice notes are transcribed UPSTREAM (_process_message_inner ->
        #    voice_pipeline) and then flow through the exact same path as typed
        #    text. Nothing should reach here; guard so it can never double-handle.
        if media_kind in ("audio", "ptt"):
            log.warning("VOICE reached handle_media_message — handled upstream; ignoring")
            return None

        # B. Visual media (Gemini vision)
        # - note intent → OCR (+ optional raise) → note_down → single confirmation
        # - otherwise → describe only (no OneDrive write)
        elif media_kind in ("image", "sticker", "user_created_sticker", "gif", "video", "document"):

            if "sticker" in media_kind:
                mime = "image/webp"
            elif media_kind in ("gif", "video"):
                mime = "video/mp4"
            elif media_kind == "document":
                mime = "application/pdf"
            else:
                mime = "image/jpeg"

            with open(tmp_path, "rb") as f:
                media_b64 = base64.b64encode(f.read()).decode("utf-8")

            from note_intent import (
                is_note_intent,
                wants_condensed_note,
                strip_caption_noise,
            )

            caption = (text_content or "").strip()
            # Prefer real user caption; strip reaction wrappers and quoted bot text
            # so a sticker reaction quoting "note save ho gaya" is NOT note_intent.
            caption_for_intent = strip_caption_noise(caption)
            # Drop injected [Quoted Message] blocks from intent matching
            caption_for_intent = re.split(
                r"\[Quoted Message\]:",
                caption_for_intent,
                maxsplit=1,
                flags=re.I,
            )[0].strip()
            caption_for_intent = re.sub(
                r"\[User is reacting to your previous message[^\]]*\]",
                " ",
                caption_for_intent,
                flags=re.I,
            ).strip()
            note_intent = is_note_intent(caption_for_intent)
            want_summary = wants_condensed_note(caption_for_intent)
            log.info(
                "IMAGE_NOTE_INTENT match=%s condensed=%s caption=%r reaction=%s",
                note_intent,
                want_summary,
                caption_for_intent[:80],
                is_reaction_to_bot,
            )

            def _vision_call(system: str, user_text: str, max_tok: int):
                return client_gemini.chat.completions.create(
                    model=GEMINI_MODEL,
                    messages=[
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_text},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{mime};base64,{media_b64}"
                                    },
                                },
                            ],
                        },
                    ],
                    max_tokens=max_tok,
                )

            # =====================================================================
            # 1. OCR / NOTE EXTRACTION PATH
            # =====================================================================
            if note_intent and media_kind in (
                "image", "sticker", "user_created_sticker", "gif", "video"
            ):
                if want_summary:
                    extract_sys = (
                        "Extract the content of this image for a journal note. "
                        "User asked for a SUMMARY / key points. Output a clear structured "
                        "summary only — no chatty intro, no 'here is', no 'noted'."
                    )
                    max_tok = 1200
                else:
                    extract_sys = (
                        "OCR / extract ALL readable text and meaningful content from this "
                        "image WORD-FOR-WORD for a journal note. Preserve headings, bullets, "
                        "numbers, and wording. Do NOT summarize, shorten, or omit points. "
                        "Do NOT add commentary, intro, or 'noted'. Output only the extracted content."
                    )
                    max_tok = 2048
                try:
                    gemini_response = _vision_call(
                        extract_sys,
                        caption_for_intent
                        or "Extract all text/content from this image.",
                        max_tok,
                    )
                    choice = gemini_response.choices[0]
                    extracted = (choice.message.content or "").strip()
                    finish = getattr(choice, "finish_reason", None) or ""
                    # Raise budget only if model hit token ceiling on a full OCR
                    if (
                        not want_summary
                        and str(finish).lower() in ("length", "max_tokens", "other")
                        and len(extracted) > 1500
                    ):
                        log.info(
                            "IMAGE_OCR truncated finish=%s — retry max_tokens=4096",
                            finish,
                        )
                        gemini_response = _vision_call(
                            extract_sys,
                            caption_for_intent
                            or "Extract all text/content from this image.",
                            4096,
                        )
                        extracted = (
                            gemini_response.choices[0].message.content or ""
                        ).strip()
                except Exception as e:
                    log.error("IMAGE_NOTE_OCR_ERROR %s", e)
                    return (
                        "Image se text nahi nikal saka — dobara bhejo ya text paste karo."
                    )

                if not extracted or len(extracted) < 8:
                    return "Image se readable content nahi mila — note save nahi hua."

                try:
                    from agent_tools import execute_tool

                    obs = execute_tool(
                        "note_down",
                        {"content": extracted},
                        {
                            "chat_id": chat_id,
                            "sender_id": sender_id,
                            "sender_num": sender_num,
                        },
                    )
                except Exception as e:
                    log.error("IMAGE_NOTE_TOOL_ERROR %s", e)
                    return f"Note save fail hua: {e}"

                log.info(
                    "IMAGE_NOTE_DOWN chars=%s obs=%s",
                    len(extracted),
                    str(obs)[:120],
                )
                # Single reply only — do not fall through to describe path
                if "Permission denied" in str(obs):
                    return "Note down sirf bot owner ke liye available hai."
                if str(obs).startswith("Failed") or str(obs).startswith("Empty"):
                    return f"Note save nahi hua: {obs}"
                if "Successfully saved" in str(obs) or "save ho" in str(obs).lower():
                    return (
                        f"OneDrive (MojoAgent) mein note save ho gaya ✅ "
                        f"({len(extracted)} chars)."
                    )
                return str(obs)


            # -----------------------------------------------------------------
            # Classic visual path (UNCHANGED from last known-good reaction replies)
            # Full text_content is the user prompt — includes reaction_note + prior
            # bot message when this is a sticker/image reaction to the bot.
            # Note-intent path above already returned if applicable.
            # -----------------------------------------------------------------
            user_prompt = (
                text_content
                if (text_content and text_content.strip())
                else "What is in this media?"
            )
            gemini_response = client_gemini.chat.completions.create(
                model=GEMINI_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are Mojo, the AI assistant for Mojo AI Agency. Someone sent "
                            "or replied to an image, sticker, GIF, video, or document. Extract details, "
                            "describe it, or react naturally based on the user's prompt. Keep it WhatsApp-short."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime};base64,{media_b64}"
                                },
                            },
                        ],
                    },
                ],
            )
            return gemini_response.choices[0].message.content


        else:
            return None
            
    except Exception as e:
        log.exception(f"Error downloading/processing media: {e}")
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def send_proactive_message(chat_id, text):
    """Send a message that ISN'T a reply to anything. Needed because reminders
    fire on a timer, not in response to an incoming WhatsApp message — this is
    the one place the bot speaks first.

    Raises on failure so callers (send_message_to tool) never report a false
    "Message sent" (prod 2026-10-15: LID resolve failed but OBS claimed success).
    """
    try:
        user, server = chat_id.split("@", 1)
        jid = build_jid(user, server=server)
        client.send_message(jid, text, mentions_are_lids=True)
    except Exception as e:
        log.error(f"Error sending proactive message to {chat_id}: {e}")
        raise


def extract_reminder_data_via_ai(text_content, user_tz_str):
    """Uses Groq/Llama-3 in JSON mode to perfectly parse multiple complex times and recurrences."""
    now_utc = datetime.now(timezone.utc)
    
    try:
        tz = ZoneInfo(user_tz_str)
    except Exception:
        tz = ZoneInfo(DEFAULT_TIMEZONE)
        user_tz_str = DEFAULT_TIMEZONE
        
    now_local = now_utc.astimezone(tz)
    
    system_prompt = f"""You are an advanced time-parsing engine for WhatsApp reminders.
Users often write in Roman Urdu / mixed English-Urdu (e.g. "1 min me paani peena hai", "remind mér ek minute me", "roz subah 7 baje").
Extract the reminder details and return ONLY a valid JSON object.

Current UTC Time: {now_utc.isoformat()}
User's Local Time: {now_local.isoformat()}
User's Timezone: {user_tz_str}

Roman Urdu time hints:
- "ek min / 1 min / ek minute me" = 1 minute from now
- "do min / 2 mins" = 2 minutes
- "ek ghanta" = 1 hour
- "kal" = tomorrow
- "roz / daily / everyday" = recurring every day
- "subah / morning", "sham / evening" — map to reasonable clock times if no exact hour given

JSON Schema:
{{
  "message": "Cleaned subject only (e.g. 'paani peena hai' or 'debug'). Strip trigger words like remind/reminder/riemind/ریمائنڈ. Keep original language.",
  "is_recurring": boolean (true if daily/roz/everyday or specific weekdays),
  "recurring_days": array of lowercase English weekday names or null if everyday,
  "recurring_local_times": array of "HH:MM" 24h local times (null if not recurring),
  "one_off_utc_times": array of ISO-8601 UTC datetimes (null if recurring)
}}

If you cannot parse any concrete time, still return valid JSON with empty arrays so the caller can ask for clarification."""

    try:
        response = client_ai.chat.completions.create(
            model=MODEL_NAME, 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text_content}
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=500,
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        log.error(f"Error in AI JSON reminder parsing: {e}")
        return None

def get_user_timezone(sender_id):
    try:
        response = supabase.table("contacts").select("timezone").eq("sender_id", sender_id).execute()
        if response.data and response.data[0].get("timezone"):
            return response.data[0]["timezone"]
    except Exception as e:
        log.error(f"Error fetching timezone for {sender_id}: {e}")
    return None

def set_user_timezone(sender_id, tz_string):
    try:
        supabase.table("contacts").update({"timezone": tz_string}).eq("sender_id", sender_id).execute()
    except Exception as e:
        log.error(f"Error saving timezone for {sender_id}: {e}")

def maybe_set_timezone(sender_id, text_content):
    match = TZ_OFFSET_RE.search(text_content)
    if not match:
        return None
    raw = match.group(1)
    try:
        if ":" in raw or "." in raw:
            sign = -1 if raw.strip().startswith("-") else 1
            hh, mm = re.split(r"[:.]", raw.lstrip("+-"))
            offset = sign * (int(hh) + int(mm) / 60)
        else:
            offset = float(raw)
    except ValueError:
        return None
    if not (-12 <= offset <= 14):
        return "That doesn't look like a real UTC offset — try something like +5 or -8."
    set_user_timezone(sender_id, offset)
    sign_str = f"+{offset:g}" if offset >= 0 else f"{offset:g}"
    return f"Got it — using UTC{sign_str} for your reminders from now on. 🕒"

def generate_reminder_confirmation(chat_id, sender_id, message_text, schedule_desc, history_limit=20):
    """Fast template confirmation — avoids an extra LLM call (was a major rate-limit / latency source).
    Agent loop will polish the final WhatsApp reply if needed."""
    subj = (message_text or "your reminder").strip().strip('"').strip()
    # Keep it short and bilingual-friendly (Roman Urdu / English)
    if schedule_desc:
        return f'Reminder set — "{subj}" {schedule_desc} 🚀'
    return f'Reminder set — "{subj}" 🚀'



def handle_reminder_request(chat_id, sender_id, text_content, msg_time):
    user_tz = get_user_timezone(sender_id)

    # --- AI Timezone Detection for First-Time Users ---
    if user_tz is None:
        log.info("TIMEZONE first-time reminder for %s, checking for location cues...", sender_id)
        current_date = datetime.now(timezone.utc).strftime("%B %d, %Y")
        
        ai_tz_prompt = (
            f"Today is {current_date}. The user wants to set a reminder: '{text_content}'. "
            "If they mentioned a specific country, city, or timezone (like 'Canada', 'London', 'EST'), "
            "reply ONLY with the exact IANA timezone database name (e.g., 'America/Toronto', 'Europe/London', 'Asia/Dubai'). "
            "If no location is mentioned at all, reply EXACTLY with: NONE"
        )
        try:
            ai_tz = client_ai.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": ai_tz_prompt}],
                temperature=0,
                max_tokens=40,
            ).choices[0].message.content.strip()

            if ai_tz != "NONE" and "/" in ai_tz:
                user_tz = ai_tz
                set_user_timezone(sender_id, user_tz)
                log.info("TIMEZONE_SET automatically set %s to %s", sender_id, user_tz)
            else:
                return "I can definitely set that up! Since this is your first time, please let me know your city or country so I get the timing exactly right."
        except Exception as e:
            log.warning("Error checking AI timezone: %s", e)
            user_tz = DEFAULT_TIMEZONE
    # --- END TIMEZONE ---

    # 1. Ask the AI to parse the times into structured JSON arrays
    parsed_data = extract_reminder_data_via_ai(text_content, user_tz)
    
    if not parsed_data or (not parsed_data.get("one_off_utc_times") and not parsed_data.get("recurring_local_times")):
        return ('Sure — what time? Try something like "remind me in 1 min and 2 mins", '
                '"remind me at 4pm and 7pm", or "remind me daily to pray 5 times".')

    message_text = parsed_data.get("message", "your reminder")
    is_recurring = parsed_data.get("is_recurring", False)
    days = parsed_data.get("recurring_days")

    try:
        tz = get_tzinfo(user_tz)
    except Exception:
        tz = get_tzinfo(DEFAULT_TIMEZONE)

    now_utc = datetime.now(timezone.utc)
    
    try:
        if is_recurring:
            # Handle multiple recurring times (e.g., Pray 5 times a day)
            daily_times = parsed_data.get("recurring_local_times", [])
            
            # Get the very next valid occurrence for the base schedule
            remind_at_utc = compute_next_occurrence(daily_times, days, now_utc, user_tz)
            
            supabase.table("reminders").insert({
                "chat_id": chat_id,
                "sender_id": sender_id,
                "message": message_text,
                "remind_at": remind_at_utc.isoformat(),
                "recurring": True,
                "daily_times": daily_times,
                "days": days,
                "timezone": user_tz,
                "active": True
            }).execute()
            
            # Format nicely for the confirmation message
            am_pm_times = [datetime.strptime(t, "%H:%M").strftime("%I:%M %p") for t in daily_times]
            schedule_desc = (f"every {', '.join(d.capitalize() for d in days)}" if days else "every day") \
                + f" at {', '.join(am_pm_times)}"

        else:
            # Handle multiple separate one-off times (e.g., in 1min and 2min)
            one_off_times = parsed_data.get("one_off_utc_times", [])
            local_formatted_times = []
            
            for time_str in one_off_times:
                clean_time_str = time_str.replace("Z", "+00:00")
                remind_at_utc = datetime.fromisoformat(clean_time_str)
                
                # Guarantee UTC awareness before converting and saving
                if remind_at_utc.tzinfo is None:
                    remind_at_utc = remind_at_utc.replace(tzinfo=timezone.utc)
                
                supabase.table("reminders").insert({
                    "chat_id": chat_id,
                    "sender_id": sender_id,
                    "message": message_text,
                    "remind_at": remind_at_utc.isoformat(),
                    "recurring": False,
                    "daily_times": None,
                    "days": None,
                    "timezone": user_tz,
                    "active": True
                }).execute()
                
                local_formatted_times.append(remind_at_utc.astimezone(tz).strftime('%I:%M %p'))
            
            schedule_desc = f"at {', '.join(local_formatted_times)}"

    except Exception as e:
        log.error("Error saving reminder to database: %s", e)
        return "Something went wrong saving those times — mind trying again?"

    return generate_reminder_confirmation(chat_id, sender_id, message_text, schedule_desc)


def compute_next_occurrence(daily_times, days, after_utc, user_tz_str):
    try:
        tz = ZoneInfo(user_tz_str)
    except Exception:
        tz = ZoneInfo(DEFAULT_TIMEZONE)

    days_set = {d.lower() for d in days} if days else None
    after_local = after_utc.astimezone(tz)
    
    for day_offset in range(8):
        candidate_day = after_local + timedelta(days=day_offset)
        if days_set and candidate_day.strftime("%A").lower() not in days_set:
            continue
        for t in daily_times:
            hour, minute = map(int, t.split(":"))
            candidate_local = candidate_day.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if candidate_local > after_local:
                return candidate_local.astimezone(timezone.utc)
                
    hour, minute = map(int, daily_times[0].split(":"))
    fallback_local = (after_local + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    return fallback_local.astimezone(timezone.utc)

def list_reminders(chat_id, sender_id):
    try:
        response = supabase.table("reminders").select("*") \
            .eq("chat_id", chat_id).eq("sender_id", str(sender_id)).eq("active", True).execute()
        rows = response.data or []

        # Fallback: same chat, any sender (handles rare LID/number mismatch)
        if not rows:
            response = supabase.table("reminders").select("*") \
                .eq("chat_id", chat_id).eq("active", True).execute()
            rows = response.data or []
            if sender_id and rows:
                rows = [r for r in rows if str(r.get("sender_id")) == str(sender_id)] or rows

        if not rows:
            return "Abhi koi active reminder nahi hai."

        lines = []
        for r in rows:
            tz_val = r.get("timezone", DEFAULT_TIMEZONE)
            try:
                tz = get_tzinfo(tz_val)
            except Exception:
                tz = ZoneInfo(DEFAULT_TIMEZONE)

            dt = datetime.fromisoformat(str(r["remind_at"]).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            local_time = dt.astimezone(tz)

            if r.get("recurring"):
                schedule = f"every {', '.join(r['days'])}" if r.get("days") else "every day"
                when = f"{schedule} at {local_time.strftime('%I:%M %p')}"
            else:
                when = local_time.strftime("%b %d at %I:%M %p")
            lines.append(f'- "{r["message"]}" — {when}')
        return "Active reminders:\n" + "\n".join(lines)
    except Exception as e:
        log.exception("Error listing reminders: %s", e)
        return f"Reminders load nahi ho sake: {e}"

def reminder_scheduler():
    while True:
        try:
            now = datetime.now(timezone.utc)
            response = supabase.table("reminders").select("*") \
                .eq("active", True).lte("remind_at", now.isoformat()).execute()
            for reminder in response.data:
                try:
                    if not admin_commands.is_feature_enabled(reminder["chat_id"], "reminders"):
                        supabase.table("reminders").update({"active": False}).eq("id", reminder["id"]).execute()
                        continue
                    
                    # --- UPGRADED REMINDER DISPATCH ---
                    contacts_map, _ = get_contacts_maps()
                    user_name = contacts_map.get(reminder["sender_id"], "")
                    tag_name = f"@{user_name}" if user_name else f"@{reminder['sender_id']}"

                    system_instruction = (
                        "You are Mojo, an intelligent, warm personal WhatsApp assistant. "
                        "Your job is to deliver a quick scheduled reminder to the user.\n\n"
                        "STRICT RULES:\n"
                        "1. Keep it to ONE short, warm, and completely natural sentence.\n"
                        f"2. LANGUAGE POLICY — mirror the script of the reminder subject text below:\n{agent_tools.LANGUAGE_POLICY.strip()}\n"
                        "3. NEVER use forced slang (e.g., avoid awkward 'heads up', 'after yaar', or rigid templates).\n"
                        "4. Naturally tag the user at the start."
                    )

                    messages = [
                        {"role": "system", "content": system_instruction},
                        # Few-shot example 1
                        {"role": "user", "content": f"Remind @{reminder['sender_id']}: dawai leni hai"},
                        {"role": "assistant", "content": f"@{reminder['sender_id']} dawai lene ka time ho gaya hai, bilkul mat bhooliye ga! 💊"},
                        # Few-shot example 2
                        {"role": "user", "content": f"Remind @{reminder['sender_id']}: meeting in 5 mins"},
                        {"role": "assistant", "content": f"@{reminder['sender_id']} aap ki meeting 5 minute mein start ho rahi hai!"},
                        # Real Request
                        {"role": "user", "content": f"Remind @{reminder['sender_id']}: {reminder['message']}"}
                    ]

                    try:
                        ai_msg = client_ai.chat.completions.create(
                            model=MODEL_NAME,
                            messages=messages,
                            temperature=0.5
                        ).choices[0].message.content.strip()
                        final_msg = f"⏰ {ai_msg}"
                    except Exception as e:
                        log.warning(f"Dynamic reminder generation failed, using canned message: {e}")
                        final_msg = f"⏰ {tag_name} Reminder: {reminder['message']}"

                    send_proactive_message(reminder["chat_id"], final_msg)

                    if reminder.get("recurring") and reminder.get("daily_times"):
                        # Fetch the timezone string, default to Karachi if missing
                        user_tz_str = reminder.get("timezone", DEFAULT_TIMEZONE)
                        next_time = compute_next_occurrence(reminder["daily_times"], reminder.get("days"), now, user_tz_str)
                        supabase.table("reminders").update({
                            "remind_at": next_time.isoformat(),
                            "last_sent_at": now.isoformat()
                        }).eq("id", reminder["id"]).execute()
                    else:
                        supabase.table("reminders").update({"active": False}).eq("id", reminder["id"]).execute()
                except Exception as e:
                    log.exception("Error sending reminder %s: %s", reminder.get('id'), e)
        except Exception as e:
            log.exception("Error checking reminders: %s", e)
        time.sleep(30)



def cancel_reminders(chat_id, sender_id, text_content):
    """Deactivates matching reminders. Supports 'all'/sab and token overlap
    so Roman Urdu like 'paani wale reminders cancel' works."""
    try:
        response = supabase.table("reminders").select("*") \
            .eq("chat_id", chat_id).eq("sender_id", sender_id).eq("active", True).execute()
        if not response.data:
            return "You don't have any active reminders to cancel."

        lowered = (text_content or "").lower()
        if any(w in lowered for w in (" all", "all ", "sab ", " saare", "saari", "everything", "pure ")):
            for r in response.data:
                supabase.table("reminders").update({"active": False}).eq("id", r["id"]).execute()
            return "Cancelled all your active reminders: " + ", ".join(
                f'"{r["message"]}"' for r in response.data
            )

        q_tokens = set(re.findall(r"\w+", lowered))
        # drop common cancel verbs so they don't dilute match
        q_tokens -= {"cancel", "karo", "delete", "remove", "reminder", "reminders", "the", "to", "from", "now", "on", "wale", "wali", "wala"}
        matched = []
        for r in response.data:
            msg = (r.get("message") or "").lower()
            if msg and (msg in lowered or lowered in msg):
                matched.append(r)
                continue
            msg_tokens = set(re.findall(r"\w+", msg))
            if q_tokens & msg_tokens:
                matched.append(r)

        if not matched:
            names = ", ".join(f'"{r["message"]}"' for r in response.data)
            return f"Which one do you mean? You have: {names}"

        for r in matched:
            supabase.table("reminders").update({"active": False}).eq("id", r["id"]).execute()
        return "Cancelled: " + ", ".join(f'"{r["message"]}"' for r in matched)
    except Exception as e:
        log.exception("Error cancelling reminder: %s", e)
        return "Couldn't cancel that just now — try again?"


def compute_next_daily_time(daily_times, after):
    """Kept for anything still calling the old name — every-day case only."""
    return compute_next_occurrence(daily_times, None, after)


# 3. INITIALIZE WHATSAPP CLIENT
print("--- AIMOJO WHATSAPP AI AGENT ---")
print("Connecting... PLEASE WAIT FOR THE QR CODE.")

# Create Client — session storage.
# Local default (SESSION_DB_URL unset): fine on your own machine, wiped on any host
# with an ephemeral filesystem. Setting SESSION_DB_URL to a Postgres connection
# string is genuinely supported (confirmed straight from the compiled whatsmeow
# extension — it embeds separate SQL for both sqlite3 and postgres dialects).
#
# BUT: this isn't just app data — it's whatsmeow's own signal-protocol session
# store (sessions, prekeys, sender keys), which gets read/written MULTIPLE TIMES
# PER MESSAGE on the actual crypto path. Local sqlite = a sub-millisecond disk
# read each time. A cross-region Postgres pooler = a real network round trip each
# time, and those add up fast — this is almost certainly why replies got slow and
# the connection got flaky right after switching this on.
# Recommended: leave this UNSET while developing locally (your PC already has a
# real disk, so there's no restart-survival problem to solve here) and only set
# it when actually deploying somewhere with an ephemeral filesystem, like Render.

# Resolve session path (local file wins for testing; otherwise pull from Supabase Storage)
session_db = get_session_path()
client = NewClient(session_db)
# Capture WhatsApp's native QR payload. It rotates live; no phone number is required.
if FORCE_NEW_WA_SESSION and WA_PAIRING_TOKEN:
    client.qr(_capture_live_pairing_qr)
# Inject the LLM client and model name into the admin commands module
admin_commands.init(supabase, client, get_contacts_maps, client_ai, MODEL_NAME)

# --- Agentic tools + loop ---
import agent_tools
import agent_loop

agent_tools.init_tools(
    supabase=supabase,
    client_ai=client_ai,
    model_name=MODEL_NAME,
    business_knowledge=BUSINESS_KNOWLEDGE,
    default_timezone=DEFAULT_TIMEZONE,
    owner_sender_id=os.getenv("OWNER_SENDER_ID") or "",
    get_contacts_maps=get_contacts_maps,
    get_user_timezone=get_user_timezone,
    set_user_timezone=set_user_timezone,
    get_tzinfo=get_tzinfo,
    handle_reminder_request=handle_reminder_request,
    list_reminders=list_reminders,
    cancel_reminders=cancel_reminders,
    get_group_memory=get_group_memory,
    send_proactive_message=send_proactive_message,
    file_ops_module=file_ops,
    compute_next_occurrence=compute_next_occurrence,
    extract_reminder_data_via_ai=extract_reminder_data_via_ai,
    generate_reminder_confirmation=generate_reminder_confirmation,
    client_gemini=client_gemini,
    gemini_model=GEMINI_MODEL,
)

# RAG knowledge base (pgvector + OneDrive Documents/aimojo)
try:
    import knowledge_rag

    def _all_group_notes():
        out = {}
        for row in (supabase.table("group_memory").select("chat_id, note").execute().data or []):
            out.setdefault(row["chat_id"], []).append(row["note"])
        return out

    def _rag_vision_extract(b64, mime, name):
        from agent_loop import rag_vision_extract
        return rag_vision_extract(b64, mime, name)

    def _rag_rerank(query, passages):
        from agent_loop import rag_rerank
        return rag_rerank(query, passages)

    knowledge_rag.init(
        supabase,
        file_ops_module=file_ops,
        extract_document_text_fn=extract_document_text,
        get_notes_fn=lambda cid: get_group_memory(cid),
        all_notes_fn=_all_group_notes,
        vision_extract_fn=_rag_vision_extract,
        rerank_fn=_rag_rerank,
    )
    knowledge_rag.start_background_sync()  # boot + periodic: agency file, OneDrive (+prune), chat notes
    print(
        f"[RAG] knowledge_rag ready schema={knowledge_rag.schema_ready()} "
        f"root={knowledge_rag.knowledge_root()}"
    )
except Exception as _rag_err:
    print(f"[RAG] knowledge_rag init skipped: {_rag_err}")

agent_loop.init_agent(
    client_ai=client_ai,
    client_gemini=client_gemini,
    model_name=MODEL_NAME,
    gemini_model=GEMINI_MODEL,
    business_knowledge=BUSINESS_KNOWLEDGE,
    default_timezone=DEFAULT_TIMEZONE,
    get_user_timezone=get_user_timezone,
    get_world_clocks=get_world_clocks,
    fetch_chat_history=fetch_chat_history,
    get_contacts_maps=get_contacts_maps,
    get_group_memory=get_group_memory,
    get_tzinfo=get_tzinfo,
)

# Start health endpoint + session uploader + optional self-ping
start_health_server()
resilience.init(lambda text: _owner_notify(text))  # late-bound: _owner_notify is defined further down
# OneDrive auth alerts (token rejected by Microsoft / reconnected) go to the owner through the same
# guarded, retried delivery path as incident reports. onedrive_auth stays transport-agnostic.
onedrive_auth.set_alert_handler(
    lambda kind, text: resilience.notify_owner(text, key=f"onedrive:{kind}", cooldown_s=300)
)
resilience.start_watchdog()
# Change-detected session backup (default 30 min). Idle → zero session egress.
start_session_uploader()
start_self_ping(interval_seconds=600)         # optional, every 10 min



def send_reaction(message, chat_id, emoji):
    """React to a message (⏳ while working on a reply, ✅ once it's sent) instead
    of leaving someone staring at a chat with no signal anything's happening.
    Confirmed via your own diagnostics: ReactionMessage.key is a WACommon.MessageKey
    with remoteJID, fromMe, ID, and participant fields.
    The import is done INSIDE this function, not at the top of the file, on
    purpose — if the exact module path below turns out to be off for your
    installed neonize version, this fails quietly and only disables reactions,
    instead of crashing the entire bot on startup the way a bad top-level import
    would."""
    try:
        # type(message.Message) grabs the exact Message class your neonize version is using
        MessageClass = type(message.Message)
        
        # Create a fresh, empty message wrapper
        reaction = MessageClass()
        
        # Drill down into the structure your diagnostic confirmed and set the fields
        reaction.reactionMessage.key.remoteJID = chat_id
        reaction.reactionMessage.key.fromMe = False
        reaction.reactionMessage.key.ID = message.Info.ID
        reaction.reactionMessage.text = emoji
        
        # Send the reaction
        client.send_message(message.Info.MessageSource.Chat, reaction)
    except Exception as e:
        print(f"Reaction not sent (safe to ignore): {e}")


# --- URL extraction helpers (must stay above the event handler) ---
def extract_urls_from_text(*parts) -> list:
    """Pull http(s) URLs from plain text fragments. Fast, no object walking."""
    import re as _re
    found, seen = [], set()
    pat = _re.compile(r"https?://[^\s<>\"'\]\)]+")
    for part in parts:
        if not part or not isinstance(part, str):
            continue
        for u in pat.findall(part):
            u = u.rstrip(".,;:!?")
            if u not in seen:
                seen.add(u)
                found.append(u)
    return found


def _safe_str_attr(obj, *names):
    if obj is None:
        return ""
    for n in names:
        try:
            v = getattr(obj, n, None)
            if isinstance(v, (bytes, bytearray)):
                v = v.decode("utf-8", errors="ignore")
            if isinstance(v, str) and v.strip():
                return v.strip()
        except Exception:
            pass
    return ""


def extract_quoted_text_and_urls(ctx) -> tuple:
    """
    Return (quoted_text, urls) from ContextInfo without recursive dir()-walking
    (that was freezing process_message for 60s+ on neonize protobufs).
    Hardened: also pulls URLs from quoted conversation / extendedText / nested
    link previews so "Iski details" while quoting a link actually gets the URL.
    """
    if ctx is None:
        return "", []

    urls = []
    quoted_text = ""

    # 1) Direct string fields on contextInfo (link previews / matched text)
    for name in (
        "matchedText", "MatchedText",
        "conversionSource", "ConversionSource",
        "entryPointConversionSource", "EntryPointConversionSource",
    ):
        s = _safe_str_attr(ctx, name)
        if s:
            urls.extend(extract_urls_from_text(s))
            # matchedText is often the URL itself when user pastes a link
            if not quoted_text and s.startswith("http"):
                quoted_text = s

    # 2) externalAdReply / link preview card (current message)
    for reply_name in ("externalAdReply", "ExternalAdReply", "extAdReply", "ExtAdReply"):
        reply = getattr(ctx, reply_name, None)
        if reply is None:
            continue
        for sub in (
            "originalURL", "OriginalURL", "originalUrl",
            "sourceURL", "SourceURL", "sourceUrl",
            "mediaURL", "MediaURL", "mediaUrl",
            "thumbnailURL", "ThumbnailURL",
            "title", "Title", "body", "Body", "containsAutoReply",
        ):
            s = _safe_str_attr(reply, sub)
            if s:
                urls.extend(extract_urls_from_text(s))
                if not quoted_text and not s.startswith("http"):
                    quoted_text = s

    # 3) quotedMessage payload — dig hard for the URL the user is referring to
    quoted = getattr(ctx, "quotedMessage", None) or getattr(ctx, "QuotedMessage", None)
    if quoted is not None:
        # plain conversation
        q_conv = _safe_str_attr(quoted, "conversation", "Conversation")
        # extended text
        q_ext = getattr(quoted, "extendedTextMessage", None) or getattr(quoted, "ExtendedTextMessage", None)
        q_ext_text = _safe_str_attr(q_ext, "text", "Text") if q_ext else ""
        # also dig preview on the *quoted* extended message
        if q_ext is not None:
            q_ctx = getattr(q_ext, "contextInfo", None) or getattr(q_ext, "ContextInfo", None)
            if q_ctx is not None:
                for name in ("matchedText", "MatchedText"):
                    mt = _safe_str_attr(q_ctx, name)
                    if mt:
                        urls.extend(extract_urls_from_text(mt))
                for reply_name in ("externalAdReply", "ExternalAdReply", "extAdReply", "ExtAdReply"):
                    reply = getattr(q_ctx, reply_name, None)
                    if reply is None:
                        continue
                    for sub in (
                        "originalURL", "OriginalURL", "originalUrl",
                        "sourceURL", "SourceURL", "sourceUrl",
                        "mediaURL", "MediaURL", "mediaUrl",
                    ):
                        s = _safe_str_attr(reply, sub)
                        if s:
                            urls.extend(extract_urls_from_text(s))
        # captions on media quotes
        q_img = getattr(quoted, "imageMessage", None) or getattr(quoted, "ImageMessage", None)
        q_vid = getattr(quoted, "videoMessage", None) or getattr(quoted, "VideoMessage", None)
        q_doc = getattr(quoted, "documentMessage", None) or getattr(quoted, "DocumentMessage", None)
        q_cap = (
            _safe_str_attr(q_img, "caption", "Caption")
            or _safe_str_attr(q_vid, "caption", "Caption")
            or _safe_str_attr(q_doc, "caption", "Caption", "title", "Title", "fileName", "FileName")
        )
        # Some clients put the URL only in the quoted conversation / extended text
        piece = q_conv or q_ext_text or q_cap or ""
        if piece:
            quoted_text = piece if not quoted_text else quoted_text
            urls.extend(extract_urls_from_text(piece))
        # Final fallback: if quoted object has a string-ish canonicalUrl-style attr
        for attr in ("canonicalUrl", "CanonicalUrl", "url", "URL", "href"):
            s = _safe_str_attr(quoted, attr)
            if s:
                urls.extend(extract_urls_from_text(s))

    # dedupe urls
    out, seen = [], set()
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return quoted_text, out


def urls_from_recent_history(chat_id, limit=12) -> list:
    """Most recent URLs the user (or anyone) posted in this chat."""
    try:
        hist = fetch_chat_history(chat_id, limit) or []
        found = []
        for msg in reversed(hist):  # newest first after reverse of chrono list... 
            # hist is chronological; walk newest-first
            pass
        for msg in reversed(hist):
            found.extend(extract_urls_from_text(msg.get("content") or ""))
        out, seen = [], set()
        for u in found:
            if u not in seen:
                seen.add(u)
                out.append(u)
        return out
    except Exception as e:
        log.warning(f"URL history fallback failed: {e}")
        return []


# 4. WHATSAPP MESSAGE HANDLER (Using Decorators)

# Dedup: WhatsApp sometimes delivers the same MessageEv twice nearly simultaneously.
# Key = chat|msg_id (or chat|sender|text_hash fallback). TTL ~90s.
_RECENT_MSG_IDS: dict = {}
_RECENT_MSG_LOCK = threading.Lock()
_RECENT_MSG_TTL = 90.0


def _message_dedup_key(message) -> str:
    """Stable key for an inbound WhatsApp message."""
    try:
        info = message.Info
        mid = str(getattr(info, "ID", None) or getattr(info, "Id", None) or "")
        src = getattr(info, "MessageSource", None)
        chat = ""
        sender = ""
        if src is not None:
            cj = getattr(src, "Chat", None)
            chat = str(getattr(cj, "User", "") or "") + "@" + str(getattr(cj, "Server", "") or "")
            sj = getattr(src, "Sender", None) or getattr(src, "sender", None)
            sender = str(getattr(sj, "User", "") or "")
        if mid:
            return f"{chat}|{mid}"
        # Fallback: short hash of text + sender + second bucket
        import time as _t
        body = ""
        try:
            body = (message.Message.conversation
                    or (message.Message.extendedTextMessage.text
                        if message.Message.extendedTextMessage else "")
                    or "")[:200]
        except Exception:
            body = ""
        return f"{chat}|{sender}|{hash(body)}|{int(_t.time()) // 5}"
    except Exception:
        return ""


def _should_skip_duplicate(message) -> bool:
    key = _message_dedup_key(message)
    if not key:
        return False
    now = time.time()
    with _RECENT_MSG_LOCK:
        # purge old
        dead = [k for k, exp in _RECENT_MSG_IDS.items() if exp < now]
        for k in dead:
            _RECENT_MSG_IDS.pop(k, None)
        if key in _RECENT_MSG_IDS:
            return True
        _RECENT_MSG_IDS[key] = now + _RECENT_MSG_TTL
    return False


def _event_detail(event) -> str:
    """Return a short, low-risk event hint; never dump the full protobuf or JID."""
    parts = []
    for name in ("Code", "code", "Status", "status", "Reason", "reason", "Message", "message"):
        try:
            value = getattr(event, name, None)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            parts.append(f"{name}={str(value).strip()[:100]}")
        if len(parts) >= 3:
            break
    return "; ".join(parts) if parts else "no additional event detail"


def _session_owner_alert(text: str, key: str, cooldown_s: int = 900):
    try:
        resilience.notify_owner(text, key=key, cooldown_s=cooldown_s)
    except Exception as exc:
        log.warning("Could not queue owner alert %s: %s", key, type(exc).__name__)


@client.event(PairStatusEv)
def on_pair_status(client: NewClient, event: PairStatusEv):
    """Handle the native WhatsApp pairing result, including QR login timeout."""
    global _pairing_qr_image_data_uri
    try:
        status = int(getattr(event, "Status", 0) or 0)
        if status == PairStatusEv.SUCCESS:
            log.info("PAIRING_STATUS_SUCCESS; waiting for ConnectedEv identity confirmation")
            return
        if status != PairStatusEv.ERROR:
            return

        detail = str(getattr(event, "Error", "") or "pairing rejected")[:120]
        log.warning(
            "PAIRING_STATUS_ERROR detail=%s rotations=%s/%s cycle=%s",
            detail,
            _pairing_qr_state.rotation,
            _pairing_qr_state.max_rotations,
            _pairing_qr_state.cycle,
        )
        if not _session_connected_once and FORCE_NEW_WA_SESSION and WA_PAIRING_TOKEN:
            with _pairing_lock:
                _pairing_qr_image_data_uri = None
                _pairing_qr_state.request_restart("whatsapp_login_timeout")
            _request_pairing_qr_cycle_restart(client)
    except Exception as exc:
        log.warning("PAIRING_STATUS_HANDLER failed: %s", type(exc).__name__)


@client.event(ConnectedEv)
def on_connected(client: NewClient, event: ConnectedEv):
    """On each successful login/reconnect, identify the account before backup."""
    global _session_connected_once, _session_invalidated, _pairing_access_revoked
    global _pairing_qr_image_data_uri
    try:
        _pairing_access_revoked = True
        _session_connected_once = True
        _session_invalidated = False
        with _pairing_lock:
            _pairing_qr_state.mark_connected()
            _pairing_qr_image_data_uri = None

        # The account's own PN/LID comes from Neonize's Device record. It must never
        # be inferred from OWNER_SENDER_ID, which belongs to the human administrator.
        identity_ok = verify_bot_account_identity(client, reason="ConnectedEv")
        log.info(
            "ConnectedEv — WhatsApp connected; identity_verified=%s agent=%s",
            identity_ok,
            WA_AGENT_ID,
        )
        print("[WHATSAPP] Connected — checking bot identity before session backup")
        _send_presence_available("connect")
        start_presence_keepalive()
        _queue_session_backup(reason="ConnectedEv")
    except Exception as e:
        log.warning("ConnectedEv follow-up failed: %s", e)


@client.event(DisconnectedEv)
def on_disconnected(client: NewClient, event: DisconnectedEv):
    detail = _event_detail(event)
    log.warning("WhatsApp DisconnectedEv: %s", detail)
    if not _session_invalidated:
        _session_owner_alert(
            "⚠️ Mojo's WhatsApp connection dropped. Neonize may reconnect automatically; "
            "session backups are paused until ConnectedEv confirms the connection again. "
            f"Detail: {detail}",
            key="wa-disconnected",
            cooldown_s=900,
        )


@client.event(LoggedOutEv)
def on_logged_out(client: NewClient, event: LoggedOutEv):
    """A real WhatsApp unlink is not a transport blip: freeze uploads to protect backups."""
    global _session_invalidated
    _session_invalidated = True
    detail = _event_detail(event)
    log.critical("WhatsApp LoggedOutEv — session backup frozen; detail=%s", detail)
    _session_owner_alert(
        "🚨 WhatsApp has explicitly logged Mojo's linked device out. "
        "I have paused session uploads so this logged-out state cannot overwrite the "
        "last-known-good Supabase snapshot. Re-linking the device may require scanning "
        "a fresh QR code. Check Render logs and sessionstatus before pairing again. "
        f"Detail: {detail}",
        key="wa-logged-out",
        cooldown_s=3600,
    )


@client.event(ConnectFailureEv)
def on_connect_failure(client: NewClient, event: ConnectFailureEv):
    detail = _event_detail(event)
    log.error("WhatsApp ConnectFailureEv: %s", detail)
    _session_owner_alert(
        f"⚠️ Mojo could not establish its WhatsApp connection. The saved session has not been overwritten. Detail: {detail}",
        key="wa-connect-failure",
        cooldown_s=900,
    )


@client.event(StreamReplacedEv)
def on_stream_replaced(client: NewClient, event: StreamReplacedEv):
    global _session_upload_suspended
    detail = _event_detail(event)
    _session_upload_suspended = True
    log.error("WhatsApp StreamReplacedEv: %s; session uploads suspended for this process", detail)
    _session_owner_alert(
        "⚠️ WhatsApp replaced Mojo's active connection. This can happen when the same "
        "linked session is started elsewhere or the stream is superseded. Check Linked Devices "
        f"and ensure only the intended production instance is using this session. Detail: {detail}",
        key="wa-stream-replaced",
        cooldown_s=1800,
    )


@client.event(KeepAliveTimeoutEv)
def on_keepalive_timeout(client: NewClient, event: KeepAliveTimeoutEv):
    log.warning("WhatsApp KeepAliveTimeoutEv: %s", _event_detail(event))


@client.event(KeepAliveRestoredEv)
def on_keepalive_restored(client: NewClient, event: KeepAliveRestoredEv):
    log.info("WhatsApp KeepAliveRestoredEv: %s", _event_detail(event))


def _owner_notify(text: str) -> None:
    """Blocking send to the owner's private chat (resilience.py calls this off-thread)."""
    owner = (os.getenv("OWNER_SENDER_ID") or "").strip()
    if not owner:
        raise RuntimeError("OWNER_SENDER_ID not set — cannot notify owner")
    client.send_message(build_jid(owner, server="s.whatsapp.net"), text)


def _fast_admin_lane(client, message) -> bool:
    """Owner slash-commands bypass the whole agent pipeline (no LLM, RAG, history, DB writes first).
    Runs on its own supervised thread: slow notice, hang report with stacks, full traceback on crash.
    Returns True if the message was consumed. /upload* (needs the media pipeline) is left to the main path."""
    try:
        m = message.Message
        text = (m.conversation or (m.extendedTextMessage.text if m.extendedTextMessage else "") or "").strip()
        if not text.startswith("/") or text.lower().startswith(("/uploadimg", "/upload ")):
            return False
        info = message.Info
        if getattr(info, "IsFromMe", False):
            return False
        src = info.MessageSource
        chat_jid = getattr(src, "Chat", None)
        is_group = _jid_server(chat_jid) == "g.us"
        s_jid, s_alt = getattr(src, "Sender", None), getattr(src, "SenderAlt", None)
        number = (_jid_user(s_alt) or "Unknown") if _jid_server(s_jid) == "lid" else (_jid_user(s_jid) or "Unknown")
        if not admin_commands.is_admin_message(number, is_group):
            return False
    except Exception:
        return False  # anything odd -> let the normal pipeline decide
    if _should_skip_duplicate(message):
        return True
    resilience.run_admin(
        text,
        admin_commands.handle_admin_command,
        lambda t: client.reply_message(t, message),
        fallback_reply=lambda t: client.send_message(chat_jid, t),
    )
    return True


@client.event(MessageEv)
def on_message(client: NewClient, message: MessageEv):
    # Drop outgoing echoes before either the admin shortcut or the AI pipeline.
    try:
        if _is_own_account_message(client, message):
            return
    except Exception as e:
        log.warning("SELF_MESSAGE_FILTER_ERROR: %s", type(e).__name__)

    # Instantly hand off the heavy lifting to a background thread — daemon=True so
    # a thread that's still mid-reply when the process is stopped doesn't hang it.
    try:
        import logging as _lg
        _lg.getLogger("mojo").info("incoming MessageEv — dispatching process_message")
    except Exception:
        pass
    try:
        if _fast_admin_lane(client, message):
            return
    except Exception as e:  # never let the dispatcher itself die
        resilience.report_incident("fast admin lane error", e, stage="on_message")
    threading.Thread(target=process_message, args=(client, message), daemon=True).start()

def _jid_user(jid):
    """Safely extract the User (number/LID) from a JID."""
    if not jid: 
        return ""
    return str(getattr(jid, "User", getattr(jid, "user", "")) or "").strip()

def _jid_server(jid):
    """Safely extract the Server (s.whatsapp.net, g.us, lid) from a JID."""
    if not jid: 
        return ""
    return str(getattr(jid, "Server", getattr(jid, "server", "")) or "").strip().lower()


def _split_whatsapp_chunks(text: str, limit: int = 3500) -> list:
    """Split long replies on paragraph boundaries so WhatsApp never truncates."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    parts = []
    rest = text
    while rest:
        if len(rest) <= limit:
            parts.append(rest)
            break
        chunk = rest[:limit]
        cut = -1
        for sep in ("\n\n", "\n", ". ", "? ", "! "):
            i = chunk.rfind(sep)
            if i >= int(limit * 0.5):
                cut = i + len(sep)
                break
        if cut < 0:
            cut = chunk.rfind(" ")
            if cut < int(limit * 0.4):
                cut = limit
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# VOICE → TEXT front door
# ---------------------------------------------------------------------------
# In groups a voice note cannot carry an @mention. By default it wakes the bot only
# when it QUOTES a bot message (same rule as sticker reactions). Opt-in: transcribe
# every group voice note and let the LLM decide if it was addressed to Mojo
# ("Mojo, ...") — costs Whisper audio-seconds, hence off by default.
VOICE_GROUP_WAKEWORD = (os.getenv("VOICE_GROUP_WAKEWORD") or "0").strip().lower() in ("1", "true", "yes", "on")
VOICE_MAX_SECONDS = int(os.getenv("VOICE_MAX_SECONDS") or "600")


def _audio_seconds(msg_obj) -> int:
    for n in ("audioMessage", "AudioMessage"):
        a = getattr(msg_obj, n, None)
        if a is not None:
            try:
                return int(getattr(a, "seconds", 0) or 0)
            except Exception:
                return 0
    return 0


def _voice_known_names(chat_id, limit: int = 40) -> list:
    """Recent speakers first (ASR mangles names most), then the rest of the address book."""
    names, seen = [], set()
    try:
        cmap, _ = get_contacts_maps()
        cmap = cmap or {}
        for m in reversed(fetch_chat_history(chat_id, 30) or []):
            n = cmap.get(m.get("sender_id"))
            if n and n not in seen and not str(n).strip().isdigit():
                seen.add(n); names.append(n)
        for n in cmap.values():
            if n and n not in seen and not str(n).strip().isdigit():
                seen.add(n); names.append(n)
            if len(names) >= limit:
                break
    except Exception as e:
        log.warning("VOICE known-names failed: %s", e)
    return names[:limit]


def _voice_recent_chat(chat_id, n: int = 4) -> str:
    try:
        cmap, _ = get_contacts_maps()
        cmap = cmap or {}
        lines = []
        for m in (fetch_chat_history(chat_id, n) or [])[-n:]:
            who = "Mojo" if m.get("role") == "assistant" else cmap.get(m.get("sender_id"), "user")
            lines.append(f"{who}: {(m.get('content') or '')[:160]}")
        return "\n".join(lines)
    except Exception:
        return ""


def _chat_has_recent_url(chat_id) -> bool:
    return chat_id in LAST_URL_BY_CHAT or bool(urls_from_recent_history(chat_id, limit=10))


def _transcribe_audio_msg(msg_obj, chat_id, need_flags: bool = False):
    """Download + understand one audio message. Never raises."""
    tmp_path = None
    started = time.monotonic()
    download_ms = 0
    try:
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            tmp_path = tmp.name
        download_started = time.monotonic()
        client.download_any(msg_obj, path=tmp_path)
        download_ms = int((time.monotonic() - download_started) * 1000)
        vr = voice_pipeline.understand_voice(
            tmp_path,
            groq_client=client_ai,
            gemini_client=client_gemini,
            gemini_model=GEMINI_MODEL,
            known_names=_voice_known_names(chat_id),
            recent_chat=_voice_recent_chat(chat_id),
            need_flags=need_flags,
        )
        log.info(
            "VOICE_UNDERSTOOD raw=%r text=%r lang=%s addressed=%s link_ref=%s unclear=%s "
            "norm=%s whisper=%s download_ms=%d pipeline_ms=%d audio_duration_s=%.1f err=%r",
            vr.raw[:300], vr.text[:300], vr.language, vr.addressed_to_bot,
            vr.references_previous_link, vr.unclear, vr.normalized_by or "-",
            vr.whisper_model, download_ms, int((time.monotonic() - started) * 1000),
            vr.duration, vr.error,
        )
        return vr
    except Exception as e:
        log.exception("VOICE transcribe crashed: %s", e)
        return voice_pipeline.VoiceResult(error=str(e)[:200])
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def process_message(client, message):
    try:
        if _should_skip_duplicate(message):
            try:
                import logging as _lg
                _lg.getLogger("mojo").info(
                    "DEDUP skip duplicate MessageEv key=%s",
                    _message_dedup_key(message)[:80],
                )
            except Exception:
                pass
            return
        with resilience.track("process_message", limit_s=180):
            _process_message_inner(client, message)
    except Exception as e:
        import logging as _lg
        _lg.getLogger("mojo").exception("process_message CRASHED: %s", e)
        print(f"[PROCESS_MESSAGE CRASH] {e}")
        traceback.print_exc()
        resilience.report_incident("message handler crashed", e, stage="process_message")

def _process_message_inner(client, message):
    # Defensive second gate for callers that bypass the MessageEv dispatcher.
    if _is_own_account_message(client, message):
        return

    # Broadcast/bulk sends
    try:
        if message.Info.Multicast:
            return
    except AttributeError:
        pass

    # Pull WhatsApp's own display name for the sender
    push_name = None
    try:
        if hasattr(message.Info, "Pushname"): 
            push_name = message.Info.Pushname
        elif hasattr(message.Info, "PushName"): 
            push_name = message.Info.PushName
        elif hasattr(message.Info, "VerifiedName"):
            push_name = message.Info.VerifiedName
    except: pass

    # 1. EXTRACT ORIGINAL TEXT FIRST (Isolate from quotes)
    original_text = ""
    if message.Message.conversation:
        original_text = message.Message.conversation
    elif message.Message.extendedTextMessage and message.Message.extendedTextMessage.text:
        original_text = message.Message.extendedTextMessage.text
    elif message.Message.imageMessage and message.Message.imageMessage.caption:
        original_text = message.Message.imageMessage.caption
    elif message.Message.videoMessage and message.Message.videoMessage.caption:
        original_text = message.Message.videoMessage.caption
    elif message.Message.documentMessage and message.Message.documentMessage.caption:
        original_text = message.Message.documentMessage.caption

    text_content = original_text
    message_urls = []

    media_kind = get_media_kind(message)
    target_media_msg = None
    own_voice = media_kind in ("audio", "ptt")  # the message ITSELF is a voice note
    quoted_voice_msg = None  # a voice note being replied to (typed OR voice reply)

    # --- CHECK FOR QUOTED MESSAGES AND TAGS ---
    quoted_text = ""
    is_reply_to_bot = False
    is_bot_mentioned = False
    # Dynamically fetch the bot's current ID from the active session
    try:
        bot_jid = client.get_me().JID.User
    except Exception:
        bot_jid = ""

    # contextInfo lives on whichever message type is currently populated
    # (extendedTextMessage, imageMessage, quoted sticker, etc) — get_context_info()
    # checks them in the right order and validates the field isn't an empty
    # protobuf default before returning it. See its docstring for why that matters.
    ctx = get_context_info(message.Message)

    if ctx:
        if ctx.participant and bot_jid and bot_jid in ctx.participant:
            is_reply_to_bot = True
            
        if hasattr(ctx, "mentionedJID") and ctx.mentionedJID:
            for jid in ctx.mentionedJID:
                if bot_jid and bot_jid in jid:
                    is_bot_mentioned = True
                    
        # Quoted message + URL extraction (FAST — no recursive dir() walks)
        quoted = getattr(ctx, "quotedMessage", None) or getattr(ctx, "QuotedMessage", None)
        q_text, q_urls = extract_quoted_text_and_urls(ctx)
        if q_text:
            quoted_text = q_text
        if quoted is not None and (not media_kind or own_voice):
            # media-kind detection on quoted payload — check mimetype OR url/directPath/mediaKey
            # (quoted stubs often lack mimetype but still have downloadable media)
            def _has_media(obj, *extra):
                if obj is None:
                    return False
                for attr in ("mimetype", "URL", "url", "directPath", "mediaKey") + extra:
                    if getattr(obj, attr, None):
                        return True
                return False

            q_audio = getattr(quoted, "audioMessage", None) or getattr(quoted, "AudioMessage", None)
            q_img = getattr(quoted, "imageMessage", None) or getattr(quoted, "ImageMessage", None)
            q_sticker = getattr(quoted, "stickerMessage", None) or getattr(quoted, "StickerMessage", None)
            q_vid = getattr(quoted, "videoMessage", None) or getattr(quoted, "VideoMessage", None)
            q_doc = getattr(quoted, "documentMessage", None) or getattr(quoted, "DocumentMessage", None)
            if _has_media(q_audio):
                # Transcribed later and injected as [Quoted Message] text (no media branch).
                quoted_voice_msg = quoted
                log.info("QUOTE_MEDIA quoted audio/ptt detected — will transcribe")
            elif not media_kind and _has_media(q_img):
                media_kind = "image"
                target_media_msg = quoted
            elif not media_kind and _has_media(q_sticker):
                media_kind = "sticker"
                target_media_msg = quoted
            elif not media_kind and _has_media(q_vid):
                media_kind = "gif" if getattr(q_vid, "gifPlayback", False) else "video"
                target_media_msg = quoted
            elif not media_kind and _has_media(q_doc, "fileName", "title", "FileName", "Title"):
                media_kind = "document"
                target_media_msg = quoted

    # Append quoted text for AI context
    if quoted_text:
        if not text_content:
            text_content = f"[Quoted Message]: {quoted_text}"
        else:
            text_content = f"{text_content}\n\n[Quoted Message]: {quoted_text}"

    # URLs from current body + quote/preview
    message_urls = extract_urls_from_text(original_text, quoted_text)
    if ctx is not None:
        _, ctx_urls = extract_quoted_text_and_urls(ctx)
        for u in ctx_urls:
            if u not in message_urls:
                message_urls.append(u)

    # History fallback: ONLY when user is clearly asking about a previously shared link.
    # Do NOT inject on pure @mentions, voice questions, weather, or vague "batao".
    _ref = (original_text or "").strip().lower()
    _ref_clean = re.sub(r"@\S+", " ", _ref).strip()
    # Explicit opt-out: questions about voice notes / transcripts must never pull a URL
    _voice_intent = any(w in _ref_clean for w in (
        "voice", "voice note", "voicenote", "audio", "transcript",
        "kya bola", "kya kaha", "word to word", "word-to-word",
        "mene kya", "maine kya", "what did i say", "what i said",
    ))
    # STRONG cues name the link explicitly -> safe to force-fetch the last URL.
    _strong_link_intent = (not _voice_intent) and len(_ref_clean.split()) <= 14 and any(w in _ref_clean for w in (
        "this link", "this site", "this url", "ye link", "ye site", "ye url",
        "is link", "is site", "open this", "fetch this", "fetch latest", "latest repo",
        "is website", "ye website", "this website",
    ))
    # WEAK cues ("details", "iska", "about it"...) are everyday words — prod 2026-10-17: "Forget about
    # workseeker X and its all details" force-browsed a stale GitHub API URL and the forget never ran.
    # They only attach a NON-binding hint; the model decides whether the link is relevant.
    _weak_link_intent = (not _voice_intent) and not _strong_link_intent and len(_ref_clean.split()) <= 14 and any(w in _ref_clean for w in (
        "detail", "details", "iska", "is ka", "is ki", "uska", "us ki",
        "about this", "about it", "what is this", "ziada detail", "more detail", "full detail", "every detail",
    ))
    _link_intent = _strong_link_intent
    _quoted_has_url = bool(quoted_text and re.search(r"https?://", quoted_text))
    _referential = _link_intent or _quoted_has_url
    if not message_urls and (_referential or _weak_link_intent):
        try:
            _ms = getattr(message.Info, "MessageSource", None)
            _cj = getattr(_ms, "Chat", None)
            _sj = getattr(_ms, "Sender", None)
            _sa = getattr(_ms, "SenderAlt", None)
            _cu, _cs = _jid_user(_cj), _jid_server(_cj)
            if _cs == "lid":
                _alt = _jid_user(_sa) or _jid_user(_sj)
                _early_chat = f"{_alt}@s.whatsapp.net" if _alt and str(_alt).isdigit() else (f"{_cu}@{_cs}" if _cu and _cs else None)
            else:
                _early_chat = f"{_cu}@{_cs}" if _cu and _cs else None
        except Exception:
            _early_chat = None
        if _early_chat:
            hist_urls = urls_from_recent_history(_early_chat, limit=15)
            if not hist_urls and _early_chat in LAST_URL_BY_CHAT:
                hist_urls = [LAST_URL_BY_CHAT[_early_chat]]
            if not hist_urls:
                try:
                    _raw = f"{_cu}@{_cs}" if _cu and _cs else None
                    if _raw and _raw != _early_chat and _raw in LAST_URL_BY_CHAT:
                        hist_urls = [LAST_URL_BY_CHAT[_raw]]
                except Exception:
                    pass
            hist_urls = [u for u in hist_urls if not re.match(r"^https?://(?:www\.)?github\.com/[^/?#]+/?$", u)]
            # API endpoints are bot/tool-generated, never something the user "shared"
            hist_urls = [u for u in hist_urls if not re.match(r"^https?://api\.", u)]
            if hist_urls and not _referential:
                text_content = (text_content or "") + (
                    "\n\n[Recent link in this chat — fetch with browse_url ONLY if the user is clearly "
                    f"referring to it, otherwise ignore: {hist_urls[0]}]"
                )
                log.info("URL HISTORY HINT (non-binding) %s", hist_urls[0])
            elif hist_urls:
                message_urls = [hist_urls[0]]
                print(f"[URL HISTORY FALLBACK] chat={_early_chat} -> {message_urls}")
                try:
                    import logging as _lg
                    _lg.getLogger("mojo").info("URL HISTORY FALLBACK %s -> %s", _early_chat, message_urls)
                except Exception:
                    pass

    if message_urls:
        missing = [u for u in message_urls if u not in (text_content or "")]
        if missing:
            text_content = (text_content or "") + "\n\n[Linked URL]: " + " ".join(missing)
        print(f"[URL DETECT] {message_urls}")
        # Remember for later "Details"/"iska" replies in this chat
        try:
            _ms2 = getattr(message.Info, "MessageSource", None)
            _cj2 = getattr(_ms2, "Chat", None)
            _cu2, _cs2 = _jid_user(_cj2), _jid_server(_cj2)
            _cid = f"{_cu2}@{_cs2}" if _cu2 and _cs2 else None
            if _cs2 == "lid":
                _sa2 = getattr(_ms2, "SenderAlt", None)
                _sj2 = getattr(_ms2, "Sender", None)
                _alt2 = _jid_user(_sa2) or _jid_user(_sj2)
                if _alt2 and str(_alt2).isdigit():
                    _cid = f"{_alt2}@s.whatsapp.net"
            if _cid and message_urls:
                LAST_URL_BY_CHAT[_cid] = message_urls[0]
        except Exception:
            pass
        try:
            import logging as _lg
            _lg.getLogger("mojo").info("URL DETECT %s quoted=%r", message_urls, (quoted_text or "")[:120])
        except Exception:
            pass
    elif any(t in (original_text or "").lower() for t in ("http", "www.", ".com", ".io", ".app", ".ai", "/")) and not (original_text or "").lstrip().startswith("/"):
        try:
            import logging as _lg
            _qm = getattr(ctx, "quotedMessage", None) or getattr(ctx, "QuotedMessage", None) if ctx else None
            _sid = getattr(ctx, "stanzaId", None) or getattr(ctx, "StanzaID", None) or getattr(ctx, "stanzaID", None) if ctx else None
            _lg.getLogger("mojo").info(
                "URL MISS original=%r quoted=%r has_ctx=%s quotedMessage=%s stanzaId=%s",
                (original_text or "")[:80],
                (quoted_text or "")[:120],
                bool(ctx),
                _qm is not None,
                _sid,
            )
        except Exception:
            pass

    if not text_content and not media_kind:
        try:
            import logging as _lg
            _lg.getLogger("mojo").info(
                "SKIP empty message (no text, no media) chat_ctx=%s",
                bool(ctx),
            )
        except Exception:
            pass
        return

    if media_kind:
        try:
            import logging as _lg
            _lg.getLogger("mojo").info(
                "MEDIA DETECTED kind=%s target_quoted=%s text=%r",
                media_kind,
                target_media_msg is not None,
                (text_content or "")[:80],
            )
        except Exception:
            pass

    # Determine Group vs Private
    is_group = False
    try:
        if message.Info.MessageSource.Chat.Server == "g.us":
            is_group = True
    except AttributeError:
        if "g.us" in str(message.Info.MessageSource.Chat):
            is_group = True

    # Get Identifiers (With LID to MSISDN Resolution)
    msg_source = getattr(message.Info, "MessageSource", None)
    
    chat_jid = getattr(msg_source, "Chat", None)
    sender_jid = getattr(msg_source, "Sender", None)
    sender_alt_jid = getattr(msg_source, "SenderAlt", None)

    # 1. Resolve Sender Number and LID dynamically
    sender_user = _jid_user(sender_jid)
    sender_server = _jid_server(sender_jid)
    alt_user = _jid_user(sender_alt_jid)
    alt_server = _jid_server(sender_alt_jid)
    
    sender_lid = None
    sender_number = "Unknown"

    # Handle incoming route (Standard vs LID)
    if sender_server == "lid":
        sender_lid = sender_user
        sender_number = alt_user if alt_user else "Unknown"
    else:
        sender_number = sender_user or "Unknown"
        sender_lid = alt_user if alt_server == "lid" else sender_number # Fallback
        
    # Set the variables for Supabase
    db_sender_id = sender_lid
    db_sender_num = sender_number
        
    # Determine the active addressing mode for this specific message
    is_lid_mode = (sender_server == "lid")

    # 2. Resolve Chat ID (Group vs Private)
    chat_user = _jid_user(chat_jid)
    chat_server = _jid_server(chat_jid)
    
    # If it's a private chat routed via LID, normalize the chat_id back to standard MSISDN
    if chat_server == "lid" and sender_number != "Unknown":
        chat_id = f"{sender_number}@s.whatsapp.net"
    elif chat_user and chat_server:
        chat_id = f"{chat_user}@{chat_server}"
    else:
        chat_id = sender_number

    if "status@broadcast" in chat_id:
        return

    if admin_commands.is_admin_message(sender_number, is_group):
        # --- /uploadimg needs media (caption or reply-to-image) ---
        low = (original_text or "").strip().lower()
        is_upload = low.startswith("/uploadimg") or low.startswith("/upload ")

        if is_upload and media_kind in ("image", "sticker", "document", "video", "gif"):
            # optional custom name from args
            name_hint = ""
            if " " in (original_text or "").strip():
                name_hint = (original_text or "").strip().split(maxsplit=1)[1].strip()
            name_hint = re.sub(r"[^\w\-]+", "_", name_hint)[:40] if name_hint else ""

            suffix = {
                "image": ".jpg",
                "sticker": ".webp",
                "video": ".mp4",
                "gif": ".mp4",
                "document": os.path.splitext(
                    getattr(
                        getattr(message.Message, "documentMessage", None),
                        "fileName",
                        None,
                    )
                    or "file.bin"
                )[1]
                or ".bin",
            }.get(media_kind, ".bin")

            prefix = name_hint or f"wa_{media_kind}"
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp_path = tmp.name
                msg_to_dl = target_media_msg if target_media_msg else message.Message
                client.download_any(msg_to_dl, path=tmp_path)

                result = file_ops.write_and_upload_file(
                    tmp_path,
                    filename_prefix=prefix,
                    ext=suffix.lstrip("."),
                    delete_local=True,
                )
                tmp_path = None  # already removed by helper
                log.info("UPLOADIMG ok kind=%s -> %s/%s", media_kind, result.get("folder"), result.get("remote_name"))
                admin_reply = (
                    f"✅ Uploaded → OneDrive/{result['folder']}/{result['remote_name']}\n"
                    f"{result.get('webUrl') or ''}"
                )
            except Exception as e:
                log.exception("UPLOADIMG failed: %s", e)
                admin_reply = f"❌ Upload failed: {e}"
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

            client.reply_message(admin_reply, message)
            return

        # normal text admin commands
        admin_reply = admin_commands.handle_admin_command(text_content)
        if admin_reply is not None:
            log.info("ADMIN_COMMAND %r", text_content)
            client.reply_message(admin_reply, message)
            return

    if not admin_commands.get_global_setting("agent_enabled", default=True):
        return

    # Voice turns are stored AFTER transcription so the DB row — which is what the agent
    # replays as the conversation — contains the transcript. (Storing first meant the model
    # never saw the quoted voice note and grabbed an older message as the operand.)
    _store_deferred = own_voice or quoted_voice_msg is not None
    if not _store_deferred:
        insert_chat_message(chat_id, db_sender_id, "user", text_content, sender_num=db_sender_num)

    upsert_contact(db_sender_id, push_name, db_sender_num)

    # ==========================================
    # LOGIC 2: CHECK IF WE SHOULD REPLY
    # ==========================================
    
    # C. Fallback textual tag check: Catch standard IDs or the bot's name
    if bot_jid and f"@{bot_jid}" in original_text.lower():
        is_bot_mentioned = True
        
    # Catch textual tags in LID groups where the bot's LID isn't known
    if "@mojo" in original_text.lower():
        is_bot_mentioned = True

    if not BOT_PN or not BOT_LID:
        refresh_bot_identities(client)
    
    learn_bot_lid_from_message(message, BOT_PN)

    is_reply_to_bot = is_quote_of_bot(ctx, BOT_PN, BOT_LID, bot_jid)

    REACTION_MEDIA = {"sticker", "image", "gif"}  # optional: add "video" if you want

    has_quote = _ctx_has_real_quote(ctx)

    # Substantive caption = USER-TYPED task only (original_text).
    # NEVER scan text_content — that includes [Quoted Message] bot text which
    # often contains words like "note" / "OneDrive" and falsely blocked reactions.
    from note_intent import is_note_intent as _ni_note, intent_head as _ni_head

    _user_cap = (original_text or "").strip()
    _user_cap_head = _ni_head(_user_cap)
    _substantive_caption = bool(_user_cap_head) and (
        _ni_note(_user_cap)
        or any(
            p in _user_cap_head
            for p in (
                "remind",
                "yaad",
                "summar",
                "kya hai",
                "what is",
                "batao",
                "batana",
                "explain",
                "translate",
                "ocr",
                "read this",
                "likh",
                "describe",
                "photo kya",
                "image kya",
            )
        )
    )

    # Group: participant is often bot LID — if LID unknown, match quoted text to our last replies
    if (
        not is_reply_to_bot
        and is_group
        and has_quote
        and media_kind in REACTION_MEDIA
        and not _substantive_caption
    ):
        if quoted_text and quoted_matches_recent_bot_reply(chat_id, quoted_text):
            is_reply_to_bot = True
            log.info("REACTION quote matched recent bot reply via chat_history")
        elif not quoted_text:
            # Opaque quote + no user task caption → soft media reaction.
            recent = fetch_chat_history(chat_id, 3)
            if len(recent) >= 2 and recent[-2].get("role") == "assistant":
                is_reply_to_bot = True
                quoted_text = recent[-2].get("content", "")
                log.info(
                    "REACTION inferred from immediate previous bot message "
                    "due to empty quote payload"
                )
    elif _substantive_caption and media_kind in REACTION_MEDIA:
        log.info(
            "SKIP_REACTION_INFER user task caption on media: %r",
            _user_cap_head[:80],
        )

    native = is_bot_natively_mentioned(ctx, BOT_PN, BOT_LID)
    text_hit = False
    if original_text:
        low = original_text.lower()
        if BOT_PN and f"@{BOT_PN}" in low:
            text_hit = True
        if BOT_LID and f"@{BOT_LID}" in low:
            text_hit = True
        if "@mojo" in low or "@aimojo" in low:
            text_hit = True

    is_bot_mentioned = native or text_hit

    # Groups: must be a reply to the bot.
    # Private: any sticker/image/GIF that quotes *something* counts as a reaction
    # (DMs often have no participant on the quote).
    is_media_reaction_to_bot = (
        media_kind in REACTION_MEDIA
        and (
            is_reply_to_bot
            or (not is_group and has_quote)
        )
    )

    # Voice notes: addressed when they QUOTE the bot (LID-less groups: match quoted
    # text against our recent replies, same trick as sticker reactions).
    if (
        own_voice and is_group and not is_reply_to_bot and has_quote
        and quoted_text and quoted_matches_recent_bot_reply(chat_id, quoted_text)
    ):
        is_reply_to_bot = True
    is_voice_to_bot = own_voice and is_reply_to_bot
    voice_wake_check = (
        own_voice and is_group and not is_voice_to_bot
        and not is_bot_mentioned and VOICE_GROUP_WAKEWORD
    )

    # Persisted (not print-only) so this is diagnosable from the synced log file,
    # not just a live console tail. This is exactly the signal needed to tell
    # apart "ctx wasn't found" vs "ctx was found but participant didn't match
    # BOT_PN/BOT_LID" vs "media_kind/is_group gating excluded it".
    log.info(
        "REACTION_CHECK media_kind=%r ctx=%s is_reply_to_bot=%s "
        "is_media_reaction_to_bot=%s is_group=%s has_quote=%s "
        "BOT_PN=%s BOT_LID=%s participant=%r",
        media_kind, bool(ctx), is_reply_to_bot,
        is_media_reaction_to_bot, is_group, has_quote,
        BOT_PN, BOT_LID,
        getattr(ctx, "participant", None) if ctx else None,
    )

    if is_group:
        if not (is_bot_mentioned or is_media_reaction_to_bot or is_voice_to_bot or voice_wake_check):
            if quoted_voice_msg is not None and not own_voice:
                insert_chat_message(chat_id, db_sender_id, "user", text_content, sender_num=db_sender_num)
            return
        if is_voice_to_bot:
            log.info("GROUP_VOICE_REPLY_TO_BOT from=%s", sender_number)
        elif is_media_reaction_to_bot and not is_bot_mentioned:
            log.info("GROUP_MEDIA_REACTION_TO_BOT kind=%s from=%s", media_kind, sender_number)
        else:
            log.info("GROUP_WAKE_WORD_DETECTED from=%s", sender_number)
    else:
        log.info("PRIVATE_MESSAGE from=%s", sender_number)

    # Classic reaction path: inject prior-reply context, then handle_media_message
    # vision (same mechanics that worked for "Sach batao" style replies).
    if is_media_reaction_to_bot:
        q = (quoted_text or "").strip()
        kind_label = {
            "sticker": "sticker",
            "image": "image",
            "gif": "GIF",
        }.get(media_kind, media_kind or "media")
        _q_ctx = q[:800] + ("…" if len(q) > 800 else "")
        reaction_note = (
            f"[User is reacting to your previous message with a {kind_label}. "
            f"Treat this as their reaction/feedback to what you said"
            + (f': "{_q_ctx}"' if _q_ctx else "")
            + ". Respond naturally to the reaction — short, in-character, same language vibe.]"
        )
        if _user_cap:
            text_content = f"{reaction_note}\n\nUser caption: {_user_cap}"
        else:
            text_content = reaction_note

    # --- TIMESTAMP EXTRACTION & OFFLINE SPAM GUARD ---
    msg_time = time.time()
    try:
        ts = message.Info.Timestamp
        extracted_time = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
        
        # If the timestamp is too large (milliseconds), convert it to seconds
        if extracted_time > 10000000000:
            extracted_time /= 1000
            
        msg_time = extracted_time
    except (AttributeError, TypeError, ValueError):
        pass

    # If the message is older than 5 minutes (300 seconds), skip replying.
    if time.time() - msg_time > 300:
        log.info(f"STALE_MESSAGE_SKIPPED from={sender_number} age={int(time.time() - msg_time)}s")
        if quoted_voice_msg is not None and not own_voice:
            insert_chat_message(chat_id, db_sender_id, "user", text_content, sender_num=db_sender_num)
        return


    # ==========================================
    # VOICE → TEXT. From here on a voice note IS a typed message:
    # note intent, email/send commands, URL follow-ups, memory, timezone,
    # reminders, tool gating, language policy — all see plain text.
    # ==========================================
    if own_voice or quoted_voice_msg is not None:
        _audio_on = admin_commands.is_feature_enabled(chat_id, "audio")

        def _say(txt):
            client.reply_message(txt, message, mentions_are_lids=is_lid_mode)

        if own_voice and not _audio_on:
            log.info("FEATURE_OFF audio disabled for %s", chat_id)
            if admin_commands.has_any_feature_enabled(chat_id):
                _say(bot_voice.say("voice_off", "ur"))
            return

        if _audio_on:
            # (a) the user's own voice note == the user's message
            if own_voice:
                _secs = _audio_seconds(message.Message)
                if _secs and _secs > VOICE_MAX_SECONDS:
                    _say(bot_voice.say("voice_too_long", "ur", mins=max(1, _secs // 60), max=VOICE_MAX_SECONDS // 60))
                    return
                _vr = _transcribe_audio_msg(
                    message.Message, chat_id,
                    need_flags=bool(voice_wake_check or _chat_has_recent_url(chat_id)),
                )
                if _vr.error and _vr.empty:
                    _say(bot_voice.say("voice_failed", "ur"))
                    return
                if _vr.empty:
                    if not voice_wake_check:
                        _say(bot_voice.say("voice_empty", "ur"))
                    return
                if voice_wake_check and not _vr.addressed_to_bot:
                    # Not for us: keep it in history (summaries/context), stay silent.
                    insert_chat_message(chat_id, db_sender_id, "user", "🎤 " + _vr.text, sender_num=db_sender_num)
                    log.info("GROUP_VOICE_NOT_ADDRESSED — stored, no reply")
                    return
                original_text = _vr.text
                media_kind = None  # → normal text path below
                LAST_VOICE_BY_CHAT[chat_id] = {"transcript": _vr.text, "ts": time.time()}
                if _vr.references_previous_link and not message_urls:
                    _hist = urls_from_recent_history(chat_id, limit=15) or (
                        [LAST_URL_BY_CHAT[chat_id]] if chat_id in LAST_URL_BY_CHAT else []
                    )
                    if _hist:
                        message_urls = [_hist[0]]
                        log.info("VOICE_URL_HISTORY_FALLBACK %s", message_urls)
            # (b) a voice note being replied to == quoted text
            if quoted_voice_msg is not None and not quoted_text:
                _qvr = _transcribe_audio_msg(quoted_voice_msg, chat_id)
                if not _qvr.empty:
                    quoted_text = _qvr.text
                    LAST_VOICE_BY_CHAT[chat_id] = {"transcript": _qvr.text, "ts": time.time()}
                else:
                    # Never leave the instruction without an operand — the model would
                    # otherwise reach for an older message. Say plainly what is missing.
                    quoted_text = "(voice note could not be transcribed — ask the user to resend it or type the text)"

        # Rebuild the one string every downstream consumer reads.
        text_content = original_text or ""
        if quoted_text:
            text_content = (text_content + "\n\n" if text_content else "") + f"[Quoted Message]: {quoted_text}"
        if message_urls:
            _missing = [u for u in message_urls if u not in text_content]
            if _missing:
                text_content += "\n\n[Linked URL]: " + " ".join(_missing)
            for _u in message_urls[:1]:
                LAST_URL_BY_CHAT[chat_id] = _u

        # Store the FINAL turn (transcript + quote) — this row is what the agent replays.
        insert_chat_message(
            chat_id, db_sender_id, "user",
            ("🎤 " + text_content) if own_voice else text_content,
            sender_num=db_sender_num,
        )

    with _timed("1. feature flags + memory + timezone"):
        if admin_commands.is_feature_enabled(chat_id, "chat_memory"):
            # FIX: Mapped to db_sender_id (LID)
            maybe_save_memory(chat_id, db_sender_id, text_content)

        # ==========================================
        # LOGIC 3: GENERATE AND SAVE AI REPLY (AGENTIC)
        # ==========================================

        lowered_text = text_content.lower()

        history_limit = detect_summary_history_limit(text_content)
        if history_limit is not None:
            print(f"[DYNAMIC CONTEXT EXTENSION] Fetching {history_limit} messages for summary request.")
        else:
            history_limit = 20

        ai_answer = None

        # Fast path: explicit timezone offset setting (still keyword for reliability)
        tz_reply = maybe_set_timezone(db_sender_id, text_content)
        if tz_reply:
            ai_answer = tz_reply

    if not ai_answer:
        if media_kind:
            with _timed("2. media handling"):
                ai_answer = handle_media_message(
                    message, media_kind, chat_id, db_sender_id, text_content,
                    target_media_msg, msg_time, history_limit,
                    is_reaction_to_bot=is_media_reaction_to_bot,
                    sender_num=db_sender_num,
                )
        else:
            # If user asks about a recent voice note but we couldn't pull quoted audio,
            # inject the cached transcript so the agent can answer "kya bola".
            _extra_note = None
            try:
                _low = (original_text or text_content or "").lower()
                _asks_voice = any(w in _low for w in (
                    "voice", "voice note", "voicenote", "kya bola", "kya kaha",
                    "word to word", "mene kya", "maine kya", "what did i say",
                    "transcript",
                ))
                if _asks_voice and chat_id in LAST_VOICE_BY_CHAT:
                    _cached = LAST_VOICE_BY_CHAT[chat_id]
                    # Only use cache from last 30 minutes
                    if time.time() - float(_cached.get("ts") or 0) < 1800:
                        _extra_note = (
                            "[Cached recent voice-note transcript for this chat]: "
                            + str(_cached.get("transcript") or "")
                        )
                        log.info(f"VOICE_CACHE_HIT chat={chat_id}")
                        # Do not force a website URL on voice questions
                        message_urls = []
            except Exception as _ve:
                log.warning(f"VOICE_CACHE error: {_ve}")

            # Agentic path — tools handle reminders, knowledge, web, memory, etc.
            if admin_commands.is_feature_enabled(chat_id, "ai_chat") or admin_commands.is_feature_enabled(chat_id, "reminders"):
                with _timed("3. agent loop (tools + LLM)"):
                    from agent_loop import run_agent
                    import logging as _logging
                    _logging.getLogger("mojo").info(
                        "run_agent chat=%s sender=%s urls=%s text=%r",
                        chat_id, db_sender_id, message_urls, (text_content or "")[:200],
                    )
                    ai_answer = run_agent(
                        chat_id=chat_id,
                        sender_id=db_sender_id,
                        sender_num=db_sender_num,
                        history_limit=history_limit,
                        is_group=is_group,
                        msg_time=msg_time,
                        force_urls=message_urls or None,
                        latest_user_text=text_content,
                        extra_user_note=_extra_note,
                    )
            else:
                log.info("FEATURE_OFF ai_chat/reminders disabled for %s", chat_id)
                if admin_commands.has_any_feature_enabled(chat_id):
                    ai_answer = "💬 AI text chat is currently turned off for this chat."
                else:
                    return

    if not ai_answer:
        return

    log.info(
        "USER_QUERY chat=%s sender=%s name=%s text=%r",
        chat_id, db_sender_id, push_name or sender_number, text_content,
    )
    log.info("AI_REPLY chat=%s text=%r", chat_id, ai_answer)

    ai_answer = _strip_self_mentions(ai_answer)
    _, reverse_map = get_contacts_maps()
    ai_answer = resolve_mentions(ai_answer, reverse_map)

    insert_chat_message(chat_id, "mojo_agent", "assistant", ai_answer)

    ai_answer = re.sub(r'^\[\d{4}-\d{2}-\d{2}\s\d{1,2}:\d{2}\s[AP]M\]\s*', '', ai_answer).strip()
    # Defense-in-depth: GFM **bold** → WhatsApp *bold*, strip ### / tables, cap lists
    try:
        from agent_loop import _format_whatsapp_reply
        ai_answer = _format_whatsapp_reply(ai_answer)
    except Exception:
        pass

    chunks = _split_whatsapp_chunks(ai_answer, limit=3500)
    if not chunks:
        chunks = [ai_answer]
    # First chunk as reply (keeps quote context); rest as follow-up messages
    client.reply_message(chunks[0], message, mentions_are_lids=is_lid_mode)
    if len(chunks) > 1:
        try:
            chat_jid = message.Info.MessageSource.Chat
            for i, part in enumerate(chunks[1:], start=2):
                client.send_message(
                    chat_jid,
                    f"(part {i}/{len(chunks)})\n{part}",
                    mentions_are_lids=is_lid_mode,
                )
        except Exception as _se:
            log.warning("follow-up chunk send failed: %s", _se)


# 5. START THE BOT
if __name__ == "__main__":
    # Start the reminder loop in the background
    scheduler_thread = threading.Thread(target=reminder_scheduler, daemon=True)
    scheduler_thread.start()
    print("[SYSTEM] Background reminder scheduler started.")

    retry_delay = 3
    while True:
        try:
            client.connect()
        except Exception as e:
            if _session_connected_once or not (FORCE_NEW_WA_SESSION and WA_PAIRING_TOKEN):
                log.critical("CRITICAL ERROR on startup: %s", e)
                break
            log.warning("WhatsApp pairing connection ended before scan; restarting login cycle: %s", type(e).__name__)

        if _session_connected_once:
            verify_bot_account_identity(client, reason="connect-return")
            try:
                _send_presence_available("startup")
                start_presence_keepalive()
            except Exception as _pe:
                log.warning("startup presence failed: %s", _pe)
            _upload_session_to_bucket(force=True)
            break

        if not (FORCE_NEW_WA_SESSION and WA_PAIRING_TOKEN):
            log.warning("WhatsApp connect returned before a linked session was established; stopping startup loop.")
            break

        # The seventh QR event means all six previously displayed QR rotations
        # expired unscanned. Stop/reconnect creates a new WhatsApp login handshake.
        with _pairing_lock:
            exhausted = _pairing_qr_state.restart_requested
            restart_reason = _pairing_qr_state.restart_reason
            _pairing_qr_state.reset_cycle()
            _pairing_qr_image_data_uri = None
            _pairing_qr_restart_worker_active = False
        log.info(
            "PAIRING_QR_CYCLE_RESTART complete reason=%s; next cycle=%s begins",
            restart_reason or ("six_unscanned" if exhausted else "login_socket_ended"),
            _pairing_qr_state.cycle,
        )
        time.sleep(retry_delay)
        retry_delay = min(retry_delay * 2, 20)
