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
    is_message_from_bot_account,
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


    def test_ignores_own_lid_sender_when_is_from_me_is_false(self):
        info = SimpleNamespace(
            IsFromMe=False,
            MessageSource=SimpleNamespace(
                Sender=SimpleNamespace(User="73109738680505:12", Server="lid"),
                SenderAlt=None,
            ),
        )
        self.assertEqual(
            is_message_from_bot_account(info, "923035898936", "73109738680505"),
            (True, "Sender:lid"),
        )

    def test_ignores_own_phone_sender_alt_even_when_sender_is_lid(self):
        info = SimpleNamespace(
            IsFromMe=False,
            MessageSource=SimpleNamespace(
                Sender=SimpleNamespace(User="9988776655443322", Server="lid"),
                SenderAlt=SimpleNamespace(User="923035898936", Server="s.whatsapp.net"),
            ),
        )
        self.assertEqual(
            is_message_from_bot_account(info, "923035898936", "1122334455667788"),
            (True, "SenderAlt:phone"),
        )

    def test_ignores_messages_marked_from_me(self):
        info = SimpleNamespace(IsFromMe=True, MessageSource=None)
        self.assertEqual(is_message_from_bot_account(info, "923035898936", "73109738680505"),
                         (True, "IsFromMe"))

    def test_does_not_ignore_another_users_lid_or_phone(self):
        info = SimpleNamespace(
            IsFromMe=False,
            MessageSource=SimpleNamespace(
                Sender=SimpleNamespace(User="1234567890123456", Server="lid"),
                SenderAlt=SimpleNamespace(User="923001112233", Server="s.whatsapp.net"),
            ),
        )
        self.assertEqual(
            is_message_from_bot_account(info, "923035898936", "73109738680505"),
            (False, ""),
        )

    def test_does_not_compare_recipient_chat_jid_as_sender(self):
        info = SimpleNamespace(
            IsFromMe=False,
            MessageSource=SimpleNamespace(
                Chat=SimpleNamespace(User="73109738680505", Server="lid"),
                Sender=SimpleNamespace(User="1234567890123456", Server="lid"),
            ),
        )
        self.assertEqual(
            is_message_from_bot_account(info, "923035898936", "73109738680505"),
            (False, ""),
        )

    def test_no_device_returns_empty_identity(self):
        self.assertEqual(extract_bot_identities(None), {"phone_number": "", "lid": ""})

    def test_session_objects_are_isolated_by_agent_not_phone_number(self):
        self.assertEqual(
            build_session_object_names("mojo"),
            (
                "agents/mojo/whatsapp_session.db",
                "agents/mojo/whatsapp_session.db.previous",
            ),
        )
        self.assertNotEqual(build_session_object_names("mojo"), build_session_object_names("agent-two"))

    def test_rejects_unsafe_agent_id(self):
        with self.assertRaises(ValueError):
            build_session_object_names("../other")


if __name__ == "__main__":
    unittest.main(verbosity=2)
