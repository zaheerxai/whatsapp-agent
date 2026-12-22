"""Offline regression tests for chat context preservation and older-reference retrieval."""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import conversation_context as C  # noqa: E402


class ReplayContextTests(unittest.TestCase):
    def test_previous_assistant_reply_is_not_truncated_at_600_chars(self):
        skill_list = (
            "With Hermes I can use these skills: "
            + ", ".join([f"skill-{i}" for i in range(70)])
            + ", himalaya, youtube-content, obsidian."
        )
        self.assertGreater(skill_list.index("himalaya"), 600)
        history = [
            {"role": "user", "sender_id": "owner", "content": "What can Hermes do?"},
            {"role": "assistant", "content": skill_list},
            {"role": "user", "sender_id": "owner", "content": "Whats himalaya"},
        ]
        replay = C.replay_history_messages(history, {"owner": "Owner"})
        self.assertEqual(replay[-2]["content"], skill_list)
        self.assertIn("himalaya", replay[-2]["content"])
        self.assertEqual(replay[-1]["content"], "Owner: Whats himalaya")

    def test_current_exchange_survives_long_older_history(self):
        history = []
        for i in range(40):
            history.extend([
                {"role": "user", "sender_id": "owner", "content": f"Question {i} " + "x" * 500},
                {"role": "assistant", "content": f"Answer {i} " + "y" * 500},
            ])
        latest_answer = "The immediately preceding answer contains the important value: cobalt-731."
        history.extend([
            {"role": "user", "sender_id": "owner", "content": "Tell me the code again"},
            {"role": "assistant", "content": latest_answer},
            {"role": "user", "sender_id": "owner", "content": "What was the code?"},
        ])
        replay = C.replay_history_messages(history, {"owner": "Owner"})
        self.assertEqual(replay[-2]["content"], latest_answer)
        self.assertIn("What was the code?", replay[-1]["content"])
        self.assertLessEqual(len(replay), C.MAX_REPLAY_MESSAGES)

    def test_older_exact_term_match_is_retrieved(self):
        old_skill_list = "Available Hermes skills include: claude-code, himalaya, obsidian, github."
        history = [
            {"role": "user", "sender_id": "owner", "content": "List Hermes skills"},
            {"role": "assistant", "content": old_skill_list},
        ]
        for i in range(30):
            history.extend([
                {"role": "user", "sender_id": "owner", "content": f"Unrelated question {i}"},
                {"role": "assistant", "content": f"Unrelated answer {i}"},
            ])
        history.append({"role": "user", "sender_id": "owner", "content": "Whats himalaya"})
        recent = history[-24:]
        block = C.build_reference_context(history, "Whats himalaya", recent_count=len(recent))
        self.assertIn("RETRIEVED EARLIER CHAT CONTEXT", block)
        self.assertIn(old_skill_list, block)
        self.assertIn("himalaya", block)

    def test_immediate_previous_assistant_message_is_not_duplicated_as_archive_context(self):
        history = [
            {"role": "assistant", "content": "Available skills include himalaya and obsidian."},
            {"role": "user", "content": "Whats himalaya"},
        ]
        self.assertEqual(
            C.build_reference_context(history, "Whats himalaya", recent_count=2),
            "",
        )

    def test_unrelated_new_question_does_not_retrieve_old_context(self):
        history = [
            {"role": "user", "sender_id": "owner", "content": "List Hermes skills"},
            {"role": "assistant", "content": "himalaya is a CLI email skill"},
            {"role": "user", "sender_id": "owner", "content": "Please find jobs in Poland"},
        ]
        self.assertEqual(C.build_reference_context(history, "Please find jobs in Poland", recent_count=2), "")

    def test_followup_without_a_distinctive_term_uses_recent_history_not_archive_search(self):
        self.assertFalse(C.should_retrieve_older_context("What does that mean?"))
        self.assertFalse(C.should_retrieve_older_context("Thanks, got it"))

    def test_reference_context_is_bounded(self):
        huge = "himalaya " + ("x " * 5000)
        history = [
            {"role": "assistant", "content": huge},
            {"role": "user", "content": "Whats himalaya"},
        ]
        block = C.build_reference_context(history, "Whats himalaya", recent_count=0, max_chars=500)
        self.assertLessEqual(len(block), 700)
        self.assertIn("himalaya", block)


if __name__ == "__main__":
    unittest.main(verbosity=2)
