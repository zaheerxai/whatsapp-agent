"""Dependency-free state machine for verified live WhatsApp QR rotations."""
from __future__ import annotations

import hashlib


class QRRotationCycle:
    """Track six distinct QR payloads, then restart on pairing/login timeout.

    The WhatsApp QR callback supplies the actual payload. Duplicate callback
    deliveries are not counted as rotations. PairStatusEv(ERROR) (or a seventh
    distinct payload) closes the cycle and asks the connection loop to restart.
    """

    def __init__(self, max_rotations: int = 6):
        if not isinstance(max_rotations, int) or max_rotations < 1:
            raise ValueError("max_rotations must be a positive integer")
        self.max_rotations = max_rotations
        self.generation = 0
        self.cycle = 1
        self.rotation = 0
        self.current_payload: bytes | None = None
        self.fingerprint: str | None = None
        self.seen_fingerprints: set[str] = set()
        self.status = "waiting_qr"
        self.restart_requested = False
        self.restart_reason: str | None = None

    def accept(self, payload: bytes, *, connected: bool = False) -> str:
        if connected or self.status == "connected":
            self.mark_connected()
            return "connected"
        if self.restart_requested:
            return "restart"

        raw = bytes(payload)
        fingerprint = hashlib.sha256(raw).hexdigest()[:12]
        if fingerprint in self.seen_fingerprints:
            return "duplicate"
        if self.rotation >= self.max_rotations:
            self.request_restart("six_rotations_exhausted")
            return "restart"

        self.seen_fingerprints.add(fingerprint)
        self.rotation += 1
        self.generation += 1
        self.current_payload = raw
        self.fingerprint = fingerprint
        self.status = "qr"
        return "qr"

    def request_restart(self, reason: str = "login_timeout") -> bool:
        """Mark the current six-QR login as exhausted and request a new socket."""
        if self.status == "connected" or self.restart_requested:
            return False
        self.current_payload = None
        self.status = "restarting"
        self.restart_requested = True
        self.restart_reason = str(reason or "login_timeout")[:80]
        return True

    def reset_cycle(self) -> None:
        """Start a fresh QR cycle while keeping browser-visible generation monotonic."""
        self.cycle += 1
        self.rotation = 0
        self.current_payload = None
        self.fingerprint = None
        self.seen_fingerprints.clear()
        self.status = "waiting_qr"
        self.restart_requested = False
        self.restart_reason = None

    def mark_connected(self) -> None:
        self.current_payload = None
        self.fingerprint = None
        self.status = "connected"
        self.restart_requested = False
        self.restart_reason = None

    def snapshot(self) -> dict:
        return {
            "status": self.status,
            "generation": self.generation,
            "cycle": self.cycle,
            "rotation": self.rotation,
            "max_rotations": self.max_rotations,
            "fingerprint": self.fingerprint,
            "unique_qrs": len(self.seen_fingerprints),
            "restart_requested": self.restart_requested,
            "restart_reason": self.restart_reason,
        }
