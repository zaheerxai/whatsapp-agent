r"""Offline tests for durable Neonize/WhatsMeow SQLite session storage.

Run: .venv\Scripts\python.exe tests\test_session_store.py
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import session_store as S


def make_session(path: Path, jid: str = "15551234567:1@s.whatsapp.net") -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS whatsmeow_device "
            "(jid TEXT PRIMARY KEY, registration_id INTEGER)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO whatsmeow_device (jid, registration_id) VALUES (?, ?)",
            (jid, 1),
        )
        conn.commit()
    finally:
        conn.close()
    return path


class FakeBucket:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.fail_download: set[str] = set()
        self.uploads: list[str] = []
        self.upload_options: dict[str, dict] = {}
        self.download_queries: list[tuple[str, dict]] = []

    def download(self, name: str, *, query_params: dict | None = None) -> bytes:
        self.download_queries.append((name, dict(query_params or {})))
        if name in self.fail_download:
            raise RuntimeError("storage connection unavailable")
        if name not in self.objects:
            raise FileNotFoundError("Object not found (404)")
        return self.objects[name]

    def upload(self, *, path: str, file, file_options: dict):
        # Mirror storage3's synchronous client: it opens the supplied filesystem path.
        assert file_options.get("upsert") == "true"
        with open(file, "rb") as source:
            self.objects[path] = source.read()
        self.uploads.append(path)
        self.upload_options[path] = dict(file_options)


class FakeStorage:
    def __init__(self):
        self.bucket = FakeBucket()

    def from_(self, name: str) -> FakeBucket:
        assert name == "wa-sessions"
        return self.bucket


class StorageError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.storage = FakeStorage()

    def tearDown(self):
        self.temp.cleanup()

    def db(self, name: str, jid: str = "15551234567:1@s.whatsapp.net") -> Path:
        return make_session(self.root / name, jid)

    def bytes_of(self, path: Path) -> bytes:
        return path.read_bytes()

    def test_supabase_missing_object_phrasing_is_classified_as_not_found(self):
        self.assertTrue(S._is_not_found(StorageError("Object not found", 400)))
        self.assertTrue(S._is_not_found(StorageError("The resource was not found", 400)))
        self.assertTrue(S._is_not_found(StorageError("not_found", 404)))

    def test_supabase_missing_bucket_and_auth_errors_are_not_not_found_objects(self):
        self.assertFalse(S._is_not_found(StorageError("Bucket not found", 404)))
        self.assertFalse(S._is_not_found(StorageError("Invalid JWT", 401)))
        self.assertFalse(S._is_not_found(StorageError("Permission denied", 403)))

    def test_session_identity_matches_only_the_expected_phone_number(self):
        matching = self.db("matching.db", "923035898936:12@s.whatsapp.net")
        other = self.db("other.db", "923161545875:3@s.whatsapp.net")

        self.assertTrue(S.session_matches_phone_number(matching, "+92 303 5898936"))
        self.assertFalse(S.session_matches_phone_number(other, "923035898936"))
        self.assertFalse(S.session_matches_phone_number(matching, "invalid"))

    def test_restore_skips_valid_session_for_another_number_and_uses_matching_previous(self):
        other = self.db("other-primary.db", "923161545875:3@s.whatsapp.net")
        matching = self.db("matching-previous.db", "923035898936:12@s.whatsapp.net")
        self.storage.bucket.objects["whatsapp_session.db"] = self.bytes_of(other)
        self.storage.bucket.objects["whatsapp_session.db.previous"] = self.bytes_of(matching)
        target = self.root / "restore" / "whatsapp_session.db"

        result = S.restore_session_from_storage(
            self.storage,
            "wa-sessions",
            target,
            expected_phone_number="923035898936",
        )

        self.assertTrue(result["restored"])
        self.assertEqual(result["source"], "whatsapp_session.db.previous")
        self.assertIn("whatsapp_session.db:account_identity_mismatch", result["errors"])
        self.assertTrue(S.session_matches_phone_number(target, "923035898936"))

    def test_inspection_requires_a_real_linked_device(self):
        empty = self.root / "empty.db"
        conn = sqlite3.connect(empty)
        conn.execute(
            "CREATE TABLE whatsmeow_device (jid TEXT PRIMARY KEY, registration_id INTEGER)"
        )
        conn.commit()
        conn.close()
        self.assertEqual(S.inspect_session_database(empty)["reason"], "no_linked_device")
        paired = self.db("paired.db")
        self.assertTrue(S.inspect_session_database(paired)["ok"])

    def test_snapshot_uses_sqlite_backup_and_contains_committed_wal_data(self):
        source = self.root / "wal.db"
        conn = sqlite3.connect(source)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE whatsmeow_device (jid TEXT PRIMARY KEY, registration_id INTEGER)"
        )
        conn.execute(
            "INSERT INTO whatsmeow_device VALUES (?, ?)",
            ("15550000001:1@s.whatsapp.net", 9),
        )
        conn.commit()

        snapshot = S.create_consistent_snapshot(source)
        try:
            self.assertTrue(S.inspect_session_database(snapshot)["ok"])
            copied = sqlite3.connect(snapshot)
            try:
                row = copied.execute(
                    "SELECT registration_id FROM whatsmeow_device"
                ).fetchone()
                self.assertEqual(row[0], 9)
            finally:
                copied.close()
        finally:
            snapshot.unlink(missing_ok=True)
            conn.close()

    def test_restore_primary_valid_object(self):
        original = self.db("primary.db")
        self.storage.bucket.objects["whatsapp_session.db"] = self.bytes_of(original)
        target = self.root / "restore" / "whatsapp_session.db"

        result = S.restore_session_from_storage(
            self.storage, "wa-sessions", target
        )

        self.assertTrue(result["restored"])
        self.assertEqual(result["source"], "whatsapp_session.db")
        self.assertTrue(S.inspect_session_database(target)["ok"])

    def test_restore_falls_back_to_previous_when_primary_is_corrupt(self):
        previous = self.db("previous.db")
        self.storage.bucket.objects["whatsapp_session.db"] = b"not a sqlite database"
        self.storage.bucket.objects["whatsapp_session.db.previous"] = self.bytes_of(previous)
        target = self.root / "whatsapp_session.db"

        result = S.restore_session_from_storage(
            self.storage, "wa-sessions", target
        )

        self.assertEqual(result["source"], "whatsapp_session.db.previous")
        self.assertTrue(S.inspect_session_database(target)["ok"])

    def test_invalid_local_database_is_quarantined_before_restore(self):
        previous = self.db("previous.db")
        self.storage.bucket.objects["whatsapp_session.db"] = self.bytes_of(previous)
        target = self.root / "whatsapp_session.db"
        target.write_bytes(b"corrupt local file")

        result = S.restore_session_from_storage(
            self.storage, "wa-sessions", target
        )

        self.assertTrue(result["restored"])
        self.assertTrue(result["quarantined"])
        self.assertTrue(S.inspect_session_database(target)["ok"])
        self.assertTrue(list(self.root.glob("whatsapp_session.db.quarantined-*")))

    def test_missing_backups_fail_closed_by_default(self):
        target = self.root / "whatsapp_session.db"
        with self.assertRaises(S.SessionStoreError):
            S.restore_session_from_storage(self.storage, "wa-sessions", target)
        self.assertFalse(target.exists())

    def test_explicit_fresh_pair_quarantines_local_db_and_all_sidecars(self):
        target = self.db("whatsapp_session.db")
        sidecars = [
            Path(str(target) + "-wal"),
            Path(str(target) + "-shm"),
            Path(str(target) + "-journal"),
        ]
        for sidecar in sidecars:
            sidecar.write_bytes(b"sidecar")

        moved = S.prepare_fresh_session(target)

        self.assertEqual(len(moved), 4)
        self.assertFalse(target.exists())
        self.assertTrue(all(not sidecar.exists() for sidecar in sidecars))
        self.assertTrue(all(Path(name).exists() for name in moved))

    def test_new_pairing_requires_explicit_opt_in(self):
        target = self.root / "whatsapp_session.db"
        result = S.restore_session_from_storage(
            self.storage, "wa-sessions", target, allow_new_session=True
        )
        self.assertFalse(result["restored"])
        self.assertTrue(result["allow_new_session"])

    def test_downloads_use_unique_cache_nonce(self):
        current = self.db("cache-nonce.db")
        self.storage.bucket.objects["whatsapp_session.db"] = self.bytes_of(current)

        first = S._download_optional(self.storage.bucket, "whatsapp_session.db")
        second = S._download_optional(self.storage.bucket, "whatsapp_session.db")

        self.assertEqual(first, self.bytes_of(current))
        self.assertEqual(second, self.bytes_of(current))
        self.assertEqual(len(self.storage.bucket.download_queries), 2)
        nonces = [
            query.get("cacheNonce")
            for _, query in self.storage.bucket.download_queries
        ]
        self.assertTrue(all(nonces))
        self.assertEqual(len(set(nonces)), 2)

    def test_backup_rotates_previous_and_verifies_primary_readback(self):
        old = self.db("old.db")
        previous_old = self.db("previous-old.db")
        current = self.db("current.db", "15550000002:1@s.whatsapp.net")
        self.storage.bucket.objects["whatsapp_session.db"] = self.bytes_of(old)
        self.storage.bucket.objects["whatsapp_session.db.previous"] = self.bytes_of(previous_old)

        result = S.backup_session_to_storage(
            self.storage, "wa-sessions", current
        )

        self.assertTrue(result["verified"])
        self.assertTrue(result["rotated_previous"])
        self.assertEqual(self.storage.bucket.upload_options["whatsapp_session.db"]["cache-control"], "0")
        self.assertEqual(self.storage.bucket.upload_options["whatsapp_session.db.previous"]["cache-control"], "0")
        self.assertEqual(
            self.storage.bucket.objects["whatsapp_session.db.previous"],
            self.bytes_of(old),
        )
        readback = self.root / "readback.db"
        readback.write_bytes(self.storage.bucket.objects["whatsapp_session.db"])
        self.assertTrue(S.inspect_session_database(readback)["ok"])

    def test_backup_skips_network_upload_when_snapshot_hash_is_unchanged(self):
        current = self.db("current.db")
        first = S.backup_session_to_storage(self.storage, "wa-sessions", current)
        upload_count = len(self.storage.bucket.uploads)

        second = S.backup_session_to_storage(
            self.storage,
            "wa-sessions",
            current,
            known_sha256=first["sha256"],
        )

        self.assertTrue(second["skipped"])
        self.assertEqual(len(self.storage.bucket.uploads), upload_count)

    def test_allow_new_session_does_not_bypass_storage_transport_failures(self):
        target = self.root / "whatsapp_session.db"
        self.storage.bucket.fail_download.update(
            {"whatsapp_session.db", "whatsapp_session.db.previous"}
        )
        with self.assertRaises(S.SessionStoreError):
            S.restore_session_from_storage(
                self.storage,
                "wa-sessions",
                target,
                allow_new_session=True,
            )
        self.assertFalse(target.exists())

    def test_backup_does_not_overwrite_when_primary_cannot_be_checked(self):
        current = self.db("current.db")
        self.storage.bucket.objects["whatsapp_session.db"] = b"keep this object unchanged"
        self.storage.bucket.fail_download.add("whatsapp_session.db")
        with self.assertRaises(S.SessionStoreError):
            S.backup_session_to_storage(self.storage, "wa-sessions", current)
        self.assertEqual(
            self.storage.bucket.objects["whatsapp_session.db"],
            b"keep this object unchanged",
        )
        self.assertEqual(self.storage.bucket.uploads, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
