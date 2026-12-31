"""Offline tests for (model x key) failover and the post-call summary."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest import mock

import groq
import httpx

import agent


def _not_found() -> groq.NotFoundError:
    resp = httpx.Response(404, request=httpx.Request("POST", "https://api.groq.com"))
    return groq.NotFoundError("model_not_found", response=resp, body=None)


class RetiredModelTest(unittest.TestCase):
    def setUp(self):
        self.tried = []
        env = mock.patch.dict(os.environ, {"GROQ_API_KEYS": "test-key"})
        env.start()
        self.addCleanup(env.stop)

    def _client(self, retired):
        def create(model, **_kwargs):
            self.tried.append(model)
            if model in retired:
                raise _not_found()
            msg = SimpleNamespace(content='{"outcome": "booked"}')
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return mock.patch("groq.Groq", return_value=client)

    def _call(self):
        call = agent.Call.__new__(agent.Call)
        call.p = {"summary_prompt": ""}
        call.history = [{"role": "user", "content": "Book me Thursday."}]
        return call

    def test_summary_survives_retired_model(self):
        with self._client({agent.SUMMARY_MODEL}):
            self.assertEqual(self._call()._summarize(), {"outcome": "booked"})
        self.assertEqual(self.tried, [agent.SUMMARY_MODEL, agent.MODEL_CHAIN_EXTRA[0]])

    def test_all_models_retired_raises(self):
        with self._client({"m", *agent.MODEL_CHAIN_EXTRA}):
            with self.assertRaises(groq.NotFoundError):
                agent.chat_with_rotation("m", messages=[])

    def test_summary_pool_is_separate(self):
        self.assertNotIn(agent.SUMMARY_MODEL, agent.MODEL_CHAIN_EXTRA)


class LiveFailoverTest(unittest.TestCase):
    """The real groq client against a local server, so its own retries count too."""

    def _serve(self, answer):
        """answer(key, model) -> (status, headers). Records every request."""
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
                key = self.headers["Authorization"].split()[-1]
                seen.append((key, model))
                status, headers = answer(key, model)
                body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "hi"}}]} if status == 200 else {"error": {}}).encode()
                self.send_response(status)
                for k, v in {**headers, "Content-Type": "application/json",
                             "Content-Length": str(len(body))}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = mock.patch.dict(os.environ, {
            "GROQ_API_KEYS": "a,b", "GROQ_BASE_URL": f"http://127.0.0.1:{server.server_port}"})
        env.start()
        self.addCleanup(env.stop)
        return seen

    def test_rate_limited_key_moves_on_without_waiting(self):
        seen = self._serve(lambda key, _m: (429, {"Retry-After": "1"}) if key == "a" else (200, {}))
        agent.chat_with_rotation("m", messages=[])
        self.assertEqual(seen, [("a", "m"), ("b", "m")])

    def test_broken_model_moves_on_to_the_next_model(self):
        # 503: over capacity. 400: the model wrote a malformed tool call (tool_use_failed).
        for status in (503, 400):
            with self.subTest(status=status):
                seen = self._serve(lambda _k, model: (status if model == "m" else 200, {}))
                model, _resp = agent.chat_with_rotation("m", messages=[])
                self.assertEqual(model, agent.MODEL_CHAIN_EXTRA[0])
                self.assertEqual(seen, [("a", "m"), ("a", model)])


class StripReasoningTest(unittest.TestCase):
    def test_cases(self):
        for raw, want in [
            ("Hello there.", "Hello there."),
            ("Draft reply.\n</think>\n\nReal reply.", "Real reply."),
            ("<think>hmm</think>Real reply.", "Real reply."),
            ("Real reply.<think>cut off", "Real reply."),
            ("Real reply.</think>", "Real reply."),
            ("", ""),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(agent._strip_reasoning(raw), want)

    def test_generate_strips(self):
        msg = SimpleNamespace(content="Draft.</think>Real.", tool_calls=None)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        call = agent.Call.__new__(agent.Call)
        call.p = {"model": "m", "temperature": 0, "max_tokens": 1, "tools": [], "system_prompt": ""}
        call.history = []
        with mock.patch("agent.chat_with_rotation", return_value=("m", resp)):
            self.assertEqual(call._generate(), ("Real.", []))


if __name__ == "__main__":
    unittest.main()
