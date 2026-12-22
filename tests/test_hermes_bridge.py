"""Offline tests for the Hermes bridge and owner/private-chat boundary."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MOJO_LOG_DIR", tempfile.mkdtemp())

import hermes_bridge as hb  # noqa: E402


class HermesConfigurationTests(unittest.TestCase):
    def test_requires_both_url_and_key(self):
        with patch.dict(os.environ, {"HERMES_API_URL": "", "HERMES_API_KEY": ""}, clear=False):
            with self.assertRaises(hb.HermesBridgeError):
                hb._configuration()

    def test_allows_tailscale_http(self):
        with patch.dict(os.environ, {
            "HERMES_API_URL": "http://100.80.133.52:8642",
            "HERMES_API_KEY": "test-secret",
        }, clear=False):
            base, key, _ = hb._configuration()
            self.assertEqual(base, "http://100.80.133.52:8642")
            self.assertEqual(key, "test-secret")

    def test_rejects_public_plain_http(self):
        with patch.dict(os.environ, {
            "HERMES_API_URL": "http://example.com:8642",
            "HERMES_API_KEY": "test-secret",
        }, clear=False):
            with self.assertRaises(hb.HermesBridgeError):
                hb._configuration()

    def test_allows_https(self):
        with patch.dict(os.environ, {
            "HERMES_API_URL": "https://hermes.example.com",
            "HERMES_API_KEY": "test-secret",
        }, clear=False):
            self.assertEqual(hb._configuration()[0], "https://hermes.example.com")


class HermesRequestTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "HERMES_API_URL": "http://100.80.133.52:8642",
            "HERMES_API_KEY": "unit-test-key",
            "HERMES_API_TIMEOUT_SECONDS": "8",
        }, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_request_sends_bearer_auth_and_json(self):
        response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: {"ok": True},
        })()
        with patch.object(hb.requests, "Session") as session_factory:
            session = session_factory.return_value.__enter__.return_value
            session.request.return_value = response
            result = hb._request("POST", "/v1/example", payload={"x": 1})
        self.assertEqual(result, {"ok": True})
        self.assertFalse(session.trust_env)
        kwargs = session.request.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer unit-test-key")
        self.assertEqual(kwargs["json"], {"x": 1})
        self.assertEqual(kwargs["timeout"], 8.0)
        self.assertIsNone(kwargs["proxies"])

    def test_request_uses_only_explicit_loopback_proxy(self):
        response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: {"ok": True},
        })()
        with patch.dict(os.environ, {"HERMES_HTTP_PROXY_URL": "http://127.0.0.1:1055"}):
            with patch.object(hb.requests, "Session") as session_factory:
                session = session_factory.return_value.__enter__.return_value
                session.request.return_value = response
                hb._request("GET", "/v1/example")
        self.assertEqual(
            session.request.call_args.kwargs["proxies"],
            {"http": "http://127.0.0.1:1055", "https": "http://127.0.0.1:1055"},
        )

    def test_rejects_non_loopback_proxy(self):
        with patch.dict(os.environ, {"HERMES_HTTP_PROXY_URL": "http://proxy.example:8080"}):
            with self.assertRaises(hb.HermesBridgeError):
                hb._request("GET", "/v1/example")

    def test_capabilities_unwraps_live_api_data_envelopes(self):
        responses = [
            {"platform": "hermes-agent", "features": {"run_submission": True, "jobs_admin": False}},
            {"object": "list", "data": [{"name": "web", "enabled": True, "configured": True, "tools": ["search"]}]},
            {"object": "list", "data": [{"name": "web-research"}, {"name": "coding"}]},
        ]
        with patch.object(hb, "_request", side_effect=responses):
            report = __import__("json").loads(hb.handle_capabilities())
        self.assertEqual(report["active_toolsets"][0]["name"], "web")
        self.assertEqual(report["active_toolsets"][0]["tools"], ["search"])
        self.assertEqual(report["available_skills"], ["web-research", "coding"])
        self.assertEqual(report["skill_count"], 2)
        self.assertIn("run_submission", report["enabled_api_features"])

    def test_task_start_uses_stable_private_session_and_idempotency(self):
        calls = []

        def fake_request(method, path, payload=None, headers=None):
            calls.append((method, path, payload, headers))
            return {"run_id": "run_test-123456", "status": "queued"}

        with patch.object(hb, "_request", side_effect=fake_request):
            first = hb.handle_task({"action": "start", "task": "Build a safe unit test"}, "92300@s.whatsapp.net")
            second = hb.handle_task({"action": "start", "task": "Build another safe unit test"}, "92300@s.whatsapp.net")

        self.assertIn("run_test-123456", first)
        self.assertEqual(calls[0][0:2], ("POST", "/v1/runs"))
        self.assertEqual(calls[0][2]["input"], "Build a safe unit test")
        self.assertIn("sandbox", calls[0][2]["instructions"])
        self.assertEqual(calls[0][3]["X-Hermes-Session-Key"], calls[1][3]["X-Hermes-Session-Key"])
        self.assertNotEqual(calls[0][3]["Idempotency-Key"], calls[1][3]["Idempotency-Key"])

    def test_status_and_stop_validate_and_use_run_id(self):
        calls = []

        def fake_request(method, path, payload=None, headers=None):
            calls.append((method, path, payload))
            if method == "GET":
                return {"status": "completed", "output": "tests passed"}
            return {"status": "stopping"}

        with patch.object(hb, "_request", side_effect=fake_request):
            status = hb.handle_task({"action": "status", "run_id": "run_test-123456"}, "chat")
            stop = hb.handle_task({"action": "stop", "run_id": "run_test-123456"}, "chat")

        self.assertIn("tests passed", status)
        self.assertIn("Stop requested", stop)
        self.assertEqual(calls[0][1], "/v1/runs/run_test-123456")
        self.assertEqual(calls[1][1], "/v1/runs/run_test-123456/stop")
        with self.assertRaises(hb.HermesBridgeError):
            hb.handle_task({"action": "status", "run_id": "../secrets"}, "chat")

    def test_schedule_creation_is_local_delivery_and_timezone_explicit(self):
        captured = {}

        def fake_request(method, path, payload=None, headers=None):
            captured.setdefault("calls", []).append((method, path, payload))
            if path == "/v1/capabilities":
                return {"features": {"jobs_admin": True}}
            captured.update(method=method, path=path, payload=payload)
            return {"id": "job_abc123", "status": "created"}

        with patch.object(hb, "_request", side_effect=fake_request):
            out = hb.handle_schedule({
                "action": "create",
                "name": "Morning review",
                "task": "Review yesterday's notes",
                "schedule": "weekdays at 9am",
            })

        self.assertIn("does not auto-send", out)
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["path"], "/api/jobs")
        self.assertEqual(captured["payload"]["timezone"], "Asia/Karachi")
        self.assertEqual(captured["payload"]["deliver"], "local")

    def test_schedule_refuses_when_jobs_admin_capability_is_off(self):
        with patch.object(hb, "_request", return_value={"features": {"jobs_admin": False}}) as mocked:
            out = hb.handle_schedule({"action": "list"})
        self.assertIn("currently disabled", out)
        self.assertEqual(mocked.call_count, 1)


class HermesOwnerGateTests(unittest.TestCase):
    def test_only_owner_in_private_chat_can_call_hermes(self):
        import agent_tools as tools

        old_owner = tools._OWNER_SENDER_ID
        tools._OWNER_SENDER_ID = "owner-id"
        self.addCleanup(setattr, tools, "_OWNER_SENDER_ID", old_owner)

        with patch.object(hb, "handle_task", return_value="started") as mocked:
            owner_ctx = {
                "sender_id": "owner-id",
                "chat_id": "923001234567@s.whatsapp.net",
                "is_group": False,
            }
            self.assertEqual(tools._tool_hermes_task({"action": "start", "task": "test"}, owner_ctx), "started")
            mocked.assert_called_once()

            non_owner = dict(owner_ctx, sender_id="someone-else")
            self.assertIn("Permission denied", tools._tool_hermes_task({"action": "start", "task": "test"}, non_owner))

            group_owner = dict(owner_ctx, chat_id="12345@g.us", is_group=True)
            self.assertIn("Permission denied", tools._tool_hermes_task({"action": "start", "task": "test"}, group_owner))

            missing_chat = dict(owner_ctx, chat_id="")
            self.assertIn("Permission denied", tools._tool_hermes_task({"action": "start", "task": "test"}, missing_chat))

    def test_tools_are_registered_as_owner_only(self):
        import agent_tools as tools
        import admin_commands

        expected = {"hermes_task", "hermes_capabilities", "hermes_schedule"}
        self.assertTrue(expected.issubset(tools.TOOL_EXECUTORS))
        schema_names = {s["function"]["name"] for s in tools.TOOL_SCHEMAS}
        self.assertTrue(expected.issubset(schema_names))
        self.assertTrue(expected.issubset(set(admin_commands.KNOWN_TOOLS)))
        self.assertTrue(expected.issubset(set(admin_commands.OWNER_ONLY_TOOLS)))
        self.assertTrue(expected.issubset(set(tools._OWNER_GATED_TOOLS)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
