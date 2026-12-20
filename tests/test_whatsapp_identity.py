"""Offline tests for WhatsApp account identity and per-agent session naming."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from whatsapp_identity import (
    build_session_object_names,
    extract_bot_identities,
    normalize_phone_number,
)


class WhatsAppIdentityTests(unittest.TestCase):
    def test_normalize_international_number(self):
        self.assertEqual(normalize_phone_number("+92 (303) 589-8936"), "923035898936")
        self.assertEqual(normalize_phone_number("0092-303-5898936"), "923035898936")
        self.assertEqual(normalize_phone_number("not a number"), "")

    def test_extracts_phone_and_lid_from_connected_device(self):
        device = SimpleNamespace(
            JID=SimpleNamespace(User="923035898936:12", Server="s.whatsapp.net"),
            LID=SimpleNamespace(User="1122334455667788", Server="lid"),
        )
        self.assertEqual(
            extract_bot_identities(device),
            {"phone_number": "923035898936", "lid": "1122334455667788"},
        )

    def test_does_not_misclassify_lid_as_phone_number(self):
        device = SimpleNamespace(
            JID=SimpleNamespace(User="1122334455667788", Server="lid"),
            LID=None,
        )
        self.assertEqual(
            extract_bot_identities(device),
            {"phone_number": "", "lid": ""},
        )

    def test_nested_id_fallback_for_lid(self):
        device = SimpleNamespace(
            JID=SimpleNamespace(User="14155550123", Server="s.whatsapp.net"),
            ID=SimpleNamespace(User="9988776655443322", Server=""),
        )
        self.assertEqual(
            extract_bot_identities(device),
            {"phone_number": "14155550123", "lid": "9988776655443322"},
        )

    def test_no_device_returns_empty_identity(self):
        self.assertEqual(extract_bot_identities(None), {"phone_number": "", "lid": ""})

    def test_session_objects_are_isolated_by_agent_and_number(self):
        self.assertEqual(
            build_session_object_names("mojo", "+92 303 5898936"),
            (
                "agents/mojo/923035898936/whatsapp_session.db",
                "agents/mojo/923035898936/whatsapp_session.db.previous",
            ),
        )
        self.assertNotEqual(
            build_session_object_names("mojo", "923035898936"),
            build_session_object_names("agent-two", "923035898936"),
        )
        self.assertNotEqual(
            build_session_object_names("mojo", "923035898936"),
            build_session_object_names("mojo", "14155550123"),
        )

    def test_rejects_unsafe_agent_id_and_invalid_number(self):
        with self.assertRaises(ValueError):
            build_session_object_names("../other", "923035898936")
        with self.assertRaises(ValueError):
            build_session_object_names("mojo", "abc")


if __name__ == "__main__":
    unittest.main(verbosity=2)
