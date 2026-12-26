"""Durable, SQLite-consistent storage for the Neonize/WhatsMeow linked-device session.

The WhatsMeow device and Signal Protocol state live in SQLite. Never copy that
live database file byte-for-byte: committed writes may still be in its WAL.
Use SQLite's online backup API, validate the snapshot, rotate a last-known-good
object in Supabase Storage, and verify the object after upload.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SessionStoreError(RuntimeError):
    """A session restore or backup could not be completed safely."""


def inspect_session_database(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Validate SQLite integrity and confirm at least one linked WhatsApp device."""
    db_path = Path(path)
    if not db_path.is_file():
        return {"ok": False, "reason": "missing_file", "bytes": 0, "devices": 0}

    try:
        size = db_path.stat().st_size
        if size < 100:
            return {"ok": False, "reason": "file_too_small", "bytes": size, "devices": 0}

        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30)
        try:
            checks = [row[0] for row in conn.execute("PRAGMA quick_check").fetchall()]
            if not checks or any(value != "ok" for value in checks):
                return {"ok": False, "reason": "sqlite_integrity_check_failed", "bytes": size, "devices": 0}

            tables = {
                row[0].lower()
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "whatsmeow_device" not in tables:
                return {"ok": False, "reason": "missing_whatsmeow_device_table", "bytes": size, "devices": 0}

            columns = {
                row[1].lower()
                for row in conn.execute("PRAGMA table_info(whatsmeow_device)").fetchall()
            }
            if "jid" not in columns:
                return {"ok": False, "reason": "missing_device_jid_column", "bytes": size, "devices": 0}

            devices = int(
                conn.execute(
                    "SELECT COUNT(*) FROM whatsmeow_device "
                    "WHERE jid IS NOT NULL AND TRIM(jid) <> ''"
                ).fetchone()[0]
            )
            if devices < 1:
                return {"ok": False, "reason": "no_linked_device", "bytes": size, "devices": 0}

            return {"ok": True, "reason": "valid", "bytes": size, "devices": devices}
        finally:
            conn.close()
    except Exception as exc:  # SQLite can raise several DB-API exception types here.
        return {
            "ok": False,
            "reason": f"sqlite_error:{type(exc).__name__}",
            "bytes": 0,
            "devices": 0,
        }


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_consistent_snapshot(
    source_path: str | os.PathLike[str],
    *,
    temp_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Create a standalone, transaction-consistent snapshot, including committed WAL data."""
    source = Path(source_path)
    if not source.is_file():
        raise SessionStoreError("The local WhatsApp session database does not exist.")

    target_dir = Path(temp_dir) if temp_dir else source.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    fd, snapshot_name = tempfile.mkstemp(
        prefix=".whatsapp-session-snapshot-",
        suffix=".db",
        dir=str(target_dir),
    )
    os.close(fd)
    snapshot = Path(snapshot_name)

    source_conn = None
    destination_conn = None
    completed = False
    try:
        source_conn = sqlite3.connect(str(source), timeout=30)
        source_conn.execute("PRAGMA busy_timeout=30000")
        destination_conn = sqlite3.connect(str(snapshot), timeout=30)
        source_conn.backup(destination_conn, pages=256, sleep=0.05)
        destination_conn.commit()
        destination_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        destination_conn.close()
        destination_conn = None
        source_conn.close()
        source_conn = None

        validation = inspect_session_database(snapshot)
        if not validation["ok"]:
            raise SessionStoreError(
                "The SQLite snapshot did not contain a valid linked-device session "
                f"({validation['reason']})."
            )
        completed = True
        return snapshot
    except Exception as exc:
        if isinstance(exc, SessionStoreError):
            raise
        raise SessionStoreError(
            f"Could not create a consistent SQLite snapshot ({type(exc).__name__})."
        ) from exc
    finally:
        if destination_conn is not None:
            destination_conn.close()
        if source_conn is not None:
            source_conn.close()
        if not completed and snapshot.exists():
            try:
                snapshot.unlink()
            except OSError:
                pass


def session_matches_phone_number(
    path: str | os.PathLike[str], expected_phone_number: str
) -> bool:
    """Return True only when the SQLite device JID belongs to the expected PN."""
    expected = "".join(ch for ch in str(expected_phone_number or "") if ch.isdigit())
    if expected.startswith("00"):
        expected = expected[2:]
    if not 7 <= len(expected) <= 15:
        return False

    db_path = Path(path)
    if not db_path.is_file():
        return False
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=10)
        try:
            rows = conn.execute(
                "SELECT jid FROM whatsmeow_device "
                "WHERE jid IS NOT NULL AND TRIM(jid) <> ''"
            ).fetchall()
        finally:
            conn.close()
        for (jid,) in rows:
            user = str(jid or "").split("@", 1)[0].split(":", 1)[0]
            digits = "".join(ch for ch in user if ch.isdigit())
            if digits == expected:
                return True
        return False
    except Exception:
        return False


def _is_not_found(exc: BaseException) -> bool:
    message = str(
        getattr(exc, "message", None) or getattr(exc, "error", None) or exc
    ).strip().lower()

    # A missing bucket is a configuration/permission problem, not a missing object.
    # Never turn it into permission to start a new QR session.
    if "bucket" in message and any(
        marker in message for marker in ("not found", "does not exist", "no such")
    ):
        return False

    for candidate in (
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        try:
            if int(candidate) == 404:
                return True
        except (TypeError, ValueError):
            pass

    # Supabase Storage versions have returned both "Object not found" and
    # "The resource was not found" for an absent object, sometimes with HTTP 400.
    return any(
        marker in message
        for marker in (
            "404",
            "not found",
            "not_found",
            "does not exist",
            "no such object",
            "no object",
        )
    )


def _download_optional(bucket_api: Any, object_name: str) -> bytes | None:
    """Download an object through a unique CDN cache key.

    Supabase may keep serving a cached representation briefly after an upsert.
    Session verification must inspect the just-written bytes, never a stale edge
    copy, so every Storage read gets a fresh cacheNonce query parameter.
    storage3 2.34.x exposes this through download(query_params=...).
    """
    try:
        data = bucket_api.download(
            object_name,
            query_params={"cacheNonce": uuid.uuid4().hex},
        )
    except Exception as exc:
        if _is_not_found(exc):
            return None
        raise SessionStoreError(
            f"Could not read the existing Supabase session object '{object_name}' "
            f"({type(exc).__name__}); refusing to overwrite an unverified backup."
        ) from exc

    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    try:
        return bytes(data)
    except Exception as exc:
        raise SessionStoreError(
            f"Supabase returned an unsupported payload for '{object_name}'."
        ) from exc


def _write_temp_bytes(data: bytes, directory: Path) -> Path:
    fd, name = tempfile.mkstemp(
        prefix=".whatsapp-session-restore-",
        suffix=".db",
        dir=str(directory),
    )
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        return path
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _quarantine_existing_session(target: Path) -> list[str]:
    """Preserve invalid local DB/sidecars for inspection instead of deleting them."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    moved: list[str] = []
    for candidate in (
        target,
        Path(str(target) + "-wal"),
        Path(str(target) + "-shm"),
        Path(str(target) + "-journal"),
    ):
        if candidate.exists():
            quarantined = candidate.with_name(candidate.name + f".quarantined-{stamp}")
            os.replace(candidate, quarantined)
            moved.append(str(quarantined))
    return moved


def prepare_fresh_session(
    target_path: str | os.PathLike[str],
) -> list[str]:
    """Quarantine the local SQLite DB and sidecars for an explicitly requested re-pair.

    Remote primary/previous backups are deliberately untouched. The new pair is
    only promoted to the primary backup after ConnectedEv and a verified upload.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return _quarantine_existing_session(target)


def _install_valid_snapshot(snapshot: Path, target: Path) -> dict[str, Any]:
    validation = inspect_session_database(snapshot)
    if not validation["ok"]:
        raise SessionStoreError(
            f"Refusing to install an invalid session snapshot ({validation['reason']})."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    quarantined = _quarantine_existing_session(target)
    os.replace(snapshot, target)

    installed = inspect_session_database(target)
    if not installed["ok"]:
        raise SessionStoreError(
            f"Restored session failed post-install validation ({installed['reason']})."
        )
    return {"validation": installed, "quarantined": quarantined}


def restore_session_from_storage(
    storage: Any,
    bucket_name: str,
    target_path: str | os.PathLike[str],
    *,
    primary_object: str = "whatsapp_session.db",
    previous_object: str = "whatsapp_session.db.previous",
    allow_new_session: bool = False,
    expected_phone_number: str | None = None,
) -> dict[str, Any]:
    """Restore the newest valid linked-device snapshot; fail closed by default."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bucket_api = storage.from_(bucket_name)
    errors: list[str] = []
    had_transport_error = False

    for object_name in (primary_object, previous_object):
        try:
            payload = _download_optional(bucket_api, object_name)
        except SessionStoreError as exc:
            had_transport_error = True
            errors.append(f"{object_name}:{type(exc).__name__}")
            continue

        if payload is None:
            errors.append(f"{object_name}:missing")
            continue

        temp_path = _write_temp_bytes(payload, target.parent)
        try:
            validation = inspect_session_database(temp_path)
            if not validation["ok"]:
                errors.append(f"{object_name}:{validation['reason']}")
                continue
            if expected_phone_number and not session_matches_phone_number(
                temp_path, expected_phone_number
            ):
                errors.append(f"{object_name}:account_identity_mismatch")
                continue

            installed = _install_valid_snapshot(temp_path, target)
            return {
                "restored": True,
                "source": object_name,
                "bytes": installed["validation"]["bytes"],
                "devices": installed["validation"]["devices"],
                "quarantined": installed["quarantined"],
                "errors": errors,
            }
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    if had_transport_error:
        raise SessionStoreError(
            "Supabase could not be checked reliably. Refusing to start a fresh WhatsApp "
            "pairing or overwrite the existing session. Check the Storage connection and retry. "
            + "; ".join(errors)
        )

    if allow_new_session:
        quarantined = _quarantine_existing_session(target)
        return {
            "restored": False,
            "source": None,
            "bytes": 0,
            "devices": 0,
            "quarantined": quarantined,
            "errors": errors,
            "allow_new_session": True,
        }

    raise SessionStoreError(
        "No valid linked-device session backup was found in Supabase Storage. "
        "Startup is blocked to prevent an accidental fresh QR session. "
        "Set ALLOW_NEW_WA_SESSION=1 only when deliberately pairing a new linked device. "
        + "; ".join(errors)
    )


def _upload_bytes(
    bucket_api: Any,
    object_name: str,
    payload: bytes,
    directory: Path,
) -> None:
    """Upload bytes through a temporary path, as required by storage3's sync API."""
    temp_path = _write_temp_bytes(payload, directory)
    try:
        bucket_api.upload(
            path=object_name,
            file=str(temp_path),
            file_options={
                "content-type": "application/octet-stream",
                "cache-control": "0",
                "upsert": "true",
            },
        )
    finally:
        try:
            temp_path.unlink()
        except OSError:
            pass


def backup_session_to_storage(
    storage: Any,
    bucket_name: str,
    source_path: str | os.PathLike[str],
    *,
    primary_object: str = "whatsapp_session.db",
    previous_object: str = "whatsapp_session.db.previous",
    known_sha256: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Rotate last-known-good, upload an online SQLite snapshot, and verify readback."""
    snapshot = create_consistent_snapshot(source_path)
    bucket_api = storage.from_(bucket_name)

    try:
        snapshot_hash = sha256_file(snapshot)
        snapshot_size = snapshot.stat().st_size
        snapshot_info = inspect_session_database(snapshot)

        if known_sha256 and snapshot_hash == known_sha256 and not force:
            return {
                "ok": True,
                "skipped": True,
                "bytes": snapshot_size,
                "sha256": snapshot_hash,
                "devices": snapshot_info["devices"],
                "rotated_previous": False,
                "verified": True,
                "uploaded_at": None,
            }

        # Read the current object before changing anything. A transient read failure
        # must never be mistaken for "missing", or it could destroy the only backup.
        current_payload = _download_optional(bucket_api, primary_object)
        rotated_previous = False
        current_validation = None

        if current_payload is not None:
            current_temp = _write_temp_bytes(current_payload, snapshot.parent)
            try:
                current_validation = inspect_session_database(current_temp)
            finally:
                try:
                    current_temp.unlink()
                except OSError:
                    pass

            if current_validation["ok"]:
                _upload_bytes(
                    bucket_api,
                    previous_object,
                    current_payload,
                    snapshot.parent,
                )
                rotated_previous = True
            # If the primary is corrupt, leave the previous object untouched.

        bucket_api.upload(
            path=primary_object,
            file=str(snapshot),
            file_options={
                "content-type": "application/octet-stream",
                "cache-control": "0",
                "upsert": "true",
            },
        )

        # Read back the exact object that will be used at the next boot. Verify both
        # the SQLite device record and the byte fingerprint, not just HTTP success.
        readback = _download_optional(bucket_api, primary_object)
        if readback is None:
            raise SessionStoreError("Supabase upload returned but the primary session object is missing.")
        readback_temp = _write_temp_bytes(readback, snapshot.parent)
        try:
            readback_validation = inspect_session_database(readback_temp)
        finally:
            try:
                readback_temp.unlink()
            except OSError:
                pass

        readback_hash = hashlib.sha256(readback).hexdigest()
        if not readback_validation["ok"] or readback_hash != snapshot_hash:
            raise SessionStoreError(
                "Supabase session backup readback did not match the validated SQLite snapshot."
            )

        return {
            "ok": True,
            "bytes": snapshot_size,
            "sha256": snapshot_hash,
            "devices": readback_validation["devices"],
            "rotated_previous": rotated_previous,
            "verified": True,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "previous_primary_valid": bool(current_validation and current_validation["ok"]),
        }
    finally:
        try:
            snapshot.unlink()
        except OSError:
            pass
