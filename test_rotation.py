"""Offline tests for (model x key) failover and the post-call summary."""
import os
import unittest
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
