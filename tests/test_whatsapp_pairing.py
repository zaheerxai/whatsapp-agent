"""Offline tests for live WhatsApp QR rotation lifecycle."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from whatsapp_pairing import QRRotationCycle


class QRRotationCycleTests(unittest.TestCase):
    def test_six_qr_rotations_are_each_exposed_for_scanning(self):
        state = QRRotationCycle(max_rotations=6)
        for index in range(1, 7):
            self.assertEqual(state.accept(f"qr-{index}".encode()), "qr")
            self.assertEqual(state.rotation, index)
            self.assertEqual(state.current_payload, f"qr-{index}".encode())
            self.assertEqual(state.status, "qr")
        self.assertFalse(state.restart_requested)

    def test_seventh_qr_event_restarts_after_six_expired_unscanned_qrs(self):
        state = QRRotationCycle(max_rotations=6)
        for index in range(6):
            state.accept(f"qr-{index}".encode())
        generation = state.generation
        self.assertEqual(state.accept(b"qr-7"), "restart")
        self.assertEqual(state.status, "restarting")
        self.assertTrue(state.restart_requested)
        self.assertIsNone(state.current_payload)
        self.assertEqual(state.generation, generation)

    def test_restart_starts_new_six_qr_cycle_without_reusing_generation(self):
        state = QRRotationCycle(max_rotations=6)
        for index in range(7):
            state.accept(str(index).encode())
        old_generation = state.generation
        state.reset_cycle()
        self.assertEqual(state.status, "waiting_qr")
        self.assertEqual(state.rotation, 0)
        self.assertEqual(state.accept(b"new-cycle-qr"), "qr")
        self.assertEqual(state.generation, old_generation + 1)
        self.assertEqual(state.rotation, 1)

    def test_successful_scan_stops_all_future_qr_rotations(self):
        state = QRRotationCycle(max_rotations=6)
        state.accept(b"live-qr")
        state.mark_connected()
        self.assertEqual(state.accept(b"late-qr"), "connected")
        self.assertEqual(state.status, "connected")
        self.assertIsNone(state.current_payload)
        self.assertFalse(state.restart_requested)


if __name__ == "__main__":
    unittest.main(verbosity=2)
