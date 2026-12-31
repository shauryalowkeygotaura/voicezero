"""Offline tests for the voice loop: no mic, speakers, model or network."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import agent


class VoiceLoopTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.log = Path(self.dir.name) / "calls.jsonl"
        for name, value in {"CALL_LOG": self.log, "stt": lambda *a, **k: "Book me Thursday",
                            "record_utterance": lambda: Path("x.wav"), "play_wav": lambda _p: None}.items():
            patcher = mock.patch.object(agent, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _call(self, content="", tools=()):
        calls = [SimpleNamespace(id=str(i), function=SimpleNamespace(name=t, arguments="{}"))
                 for i, t in enumerate(tools)]
        msg = SimpleNamespace(content=content, tool_calls=calls)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        patcher = mock.patch("agent.chat_with_rotation", return_value=("m", resp))
        patcher.start()
        self.addCleanup(patcher.stop)
        return agent.Call(agent.load_persona(agent.DEFAULT_PERSONA, {}), {})

    def _logged(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_call_is_logged_when_the_voice_fails_mid_call(self):
        call = self._call("What time on Thursday?")
        with mock.patch.object(agent, "speak", side_effect=[None, SystemExit("edge-tts failed")]):
            with self.assertRaises(SystemExit):
                agent.run_voice(call)
        record, = self._logged()
        self.assertIn("Book me Thursday", [m["content"] for m in record["transcript"]])
        self.assertEqual(record["end_reason"], "error: SystemExit")

    def test_call_is_logged_on_ctrl_c(self):
        call = self._call("What time on Thursday?")
        with mock.patch.object(agent, "speak"), \
                mock.patch.object(agent, "record_utterance", side_effect=[Path("x.wav"), KeyboardInterrupt]):
            agent.run_voice(call)
        self.assertEqual(len(self._logged()), 1)

    def test_hanging_up_is_never_silent(self):
        call = self._call("", tools=["end_call"])
        reply = call.turn("Nothing else.")
        self.assertTrue(call.ended)
        self.assertIn("goodbye", reply.lower())

    def test_tool_called_with_null_arguments(self):
        call = self._call("", tools=["end_call"])
        tool, = agent.chat_with_rotation()[1].choices[0].message.tool_calls
        tool.function.arguments = "null"
        call.turn("Nothing else.")
        self.assertTrue(call.ended)

    def test_the_caller_never_gets_silence(self):
        call = self._call("")                      # thinking cut off, nothing left to say
        self.assertEqual(call.turn("How much is it?"), agent.REPEAT_LINE)
        self.assertFalse(call.ended)


class RecordTest(unittest.TestCase):
    def test_a_late_answer_is_not_cut_short(self):
        """The time spent waiting must not eat into the time allowed for speaking."""
        quiet, loud = b"\x00\x00" * 1600, b"\x00\x10" * 1600     # 0.1 s blocks
        blocks = iter([quiet] * 130 + [loud] * 50 + [quiet] * 200)  # 13 s silent, 5 s of speech

        class Mic:
            def __init__(self, **_kw): pass
            def __enter__(self): return self
            def __exit__(self, *_a): return False
            def read(self, _n): return next(blocks), False

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"sounddevice": SimpleNamespace(
                    RawInputStream=Mic, PortAudioError=OSError)}), \
                mock.patch.object(agent.tempfile, "gettempdir", return_value=tmp):
            with wave.open(str(agent.record_utterance())) as w:
                self.assertGreaterEqual(w.getnframes() / w.getframerate(), 5.0)


if __name__ == "__main__":
    unittest.main()
