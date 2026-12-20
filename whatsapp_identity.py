"""Helpers for identifying the active WhatsApp account independently of the admin owner.

No Neonize imports live here so identity parsing can be tested without opening a socket.
"""
from __future__ import annotations

import re
from typing import Any


def _user_part(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        user = value.split("@", 1)[0].strip()
    else:
        user = str(
            getattr(value, "User", getattr(value, "user", "")) or ""
        ).strip()
    return user.split(":", 1)[0].strip()


def _server_part(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        parts = value.split("@", 1)
        return parts[1].strip().lower() if len(parts) > 1 else ""
    return str(
        getattr(value, "Server", getattr(value, "server", "")) or ""
    ).strip().lower()


def normalize_phone_number(value: Any) -> str:
    """Return a canonical international digit string, or empty if unusable."""
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    if digits.startswith("00"):
        digits = digits[2:]
    return digits if 7 <= len(digits) <= 15 else ""


def _nested_attr(value: Any, path: tuple[str, ...]) -> Any:
    current = value
    for name in path:
        current = getattr(current, name, None)
        if current is None:
            return None
    return current


def extract_bot_identities(device: Any) -> dict[str, str]:
    """Extract the connected account's phone JID and linked-device LID.

    The phone identity must come from the device's JID, not OWNER_SENDER_ID.
    LID is kept separately because modern WhatsApp chats may address the same
    account through its opaque LID rather than its phone-number JID.
    """
    if device is None:
        return {"phone_number": "", "lid": ""}

    jid = getattr(device, "JID", getattr(device, "jid", None))
    jid_user = _user_part(jid)
    jid_server = _server_part(jid)
    phone = normalize_phone_number(jid_user) if jid_server != "lid" else ""

    # Some protobuf versions wrap JIDs with missing/empty server metadata.
    # Accept a digit-only JID user in that case; never accept a LID server as PN.
    if not phone and jid and not jid_server:
        phone = normalize_phone_number(jid_user)

    lid = ""
    direct_paths = (("LID",), ("Lid",), ("lid",))
    nested_paths = (("ID",), ("Device", "LID"), ("device", "LID"))
    for path in direct_paths + nested_paths:
        candidate = _nested_attr(device, path)
        candidate_user = _user_part(candidate)
        candidate_server = _server_part(candidate)
        if not candidate_user or candidate_user == phone:
            continue
        if candidate_server == "lid" or (not candidate_server and len(path) > 0):
            lid = candidate_user
            break

    return {"phone_number": phone, "lid": lid}


def build_session_object_names(agent_id: str, phone_number: str) -> tuple[str, str]:
    """Return isolated Supabase Storage object keys for one agent/account pair."""
    profile = (agent_id or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile):
        raise ValueError("WA_AGENT_ID must be 1-64 lowercase letters, digits, '_' or '-'")
    phone = normalize_phone_number(phone_number)
    if not phone:
        raise ValueError("WA_PAIRING_PHONE_NUMBER must contain 7-15 international digits")
    prefix = f"agents/{profile}/{phone}/whatsapp_session.db"
    return prefix, prefix + ".previous"
