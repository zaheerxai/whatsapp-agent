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

    def test_native_login_timeout_restarts_after_six_unscanned_qrs(self):
        state = QRRotationCycle(max_rotations=6)
        for index in range(6):
            self.assertEqual(state.accept(f"qr-{index}".encode()), "qr")
        generation = state.generation
        self.assertTrue(state.request_restart("whatsapp_login_timeout"))
        self.assertEqual(state.status, "restarting")
        self.assertTrue(state.restart_requested)
        self.assertEqual(state.restart_reason, "whatsapp_login_timeout")
        self.assertIsNone(state.current_payload)
        self.assertEqual(state.generation, generation)

    def test_duplicate_native_payload_does_not_count_as_visible_rotation(self):
        state = QRRotationCycle(max_rotations=6)
        self.assertEqual(state.accept(b"same-qr"), "qr")
        first = state.snapshot()
        self.assertEqual(state.accept(b"same-qr"), "duplicate")
        self.assertEqual(state.rotation, 1)
        self.assertEqual(state.generation, first["generation"])
        self.assertEqual(state.snapshot()["fingerprint"], first["fingerprint"])

    def test_distinct_qrs_have_distinct_display_fingerprints(self):
        state = QRRotationCycle(max_rotations=6)
        fingerprints = set()
        for index in range(6):
            self.assertEqual(state.accept(f"distinct-qr-{index}".encode()), "qr")
            fingerprints.add(state.snapshot()["fingerprint"])
        self.assertEqual(len(fingerprints), 6)

    def test_restart_starts_new_six_qr_cycle_without_reusing_generation(self):
        state = QRRotationCycle(max_rotations=6)
        for index in range(7):
            state.accept(str(index).encode())
        old_generation = state.generation
        state.reset_cycle()
        self.assertEqual(state.status, "waiting_qr")
        self.assertEqual(state.rotation, 0)
        self.assertEqual(state.cycle, 2)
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
