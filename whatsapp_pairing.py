"""Small, dependency-free state machine for WhatsApp live QR rotations."""
from __future__ import annotations


class QRRotationCycle:
    """Expose six full WhatsApp QR lifetimes, then request a fresh login cycle.

    The seventh QR event proves that the sixth QR expired without a successful
    scan, so it is not exposed. The next connection starts a clean six-QR cycle.
    """

    def __init__(self, max_rotations: int = 6):
        if not isinstance(max_rotations, int) or max_rotations < 1:
            raise ValueError("max_rotations must be a positive integer")
        self.max_rotations = max_rotations
        self.generation = 0
        self.rotation = 0
        self.current_payload: bytes | None = None
        self.status = "waiting_qr"
        self.restart_requested = False

    def accept(self, payload: bytes, *, connected: bool = False) -> str:
        if connected or self.status == "connected":
            self.mark_connected()
            return "connected"
        if self.restart_requested:
            return "restart"
        if self.rotation >= self.max_rotations:
            self.current_payload = None
            self.status = "restarting"
            self.restart_requested = True
            return "restart"
        self.rotation += 1
        self.generation += 1
        self.current_payload = bytes(payload)
        self.status = "qr"
        return "qr"

    def reset_cycle(self) -> None:
        """Start a fresh login cycle without resetting the browser's generation ID."""
        self.rotation = 0
        self.current_payload = None
        self.status = "waiting_qr"
        self.restart_requested = False

    def mark_connected(self) -> None:
        self.current_payload = None
        self.status = "connected"
        self.restart_requested = False

    def snapshot(self) -> dict:
        return {
            "status": self.status,
            "generation": self.generation,
            "rotation": self.rotation,
            "max_rotations": self.max_rotations,
            "restart_requested": self.restart_requested,
        }
