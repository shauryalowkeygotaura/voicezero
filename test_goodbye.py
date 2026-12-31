"""Offline tests for hanging up when the caller says goodbye.

The bug: a caller who had already given every detail said "That is all, bye!"
and was asked for the reason for the visit again. The pretend model below always
asks that question, so these tests pass only if the code itself ends the call.
"""
import unittest
from types import SimpleNamespace
from unittest import mock

import agent

QUESTION = "What is the reason for your visit?"


class GoodbyeTest(unittest.TestCase):
    def setUp(self):
        msg = SimpleNamespace(content=QUESTION, tool_calls=None)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        patcher = mock.patch("agent.chat_with_rotation", return_value=("m", resp))
        self.model = patcher.start()
        self.addCleanup(patcher.stop)

    def _call(self, persona="receptionist"):
        path = agent.HERE / "personas" / f"{persona}.json"
        return agent.Call(agent.load_persona(path, {}), {})

    def test_known_bug_goodbye_ends_the_call(self):
        call = self._call()
        reply = call.turn("That is all, bye!")
        self.assertTrue(call.ended)
        self.assertEqual(call.end_reason, "caller said goodbye")
        self.assertIn("goodbye", reply.lower())
        self.assertNotIn("?", reply)
        self.model.assert_not_called()

    def test_goodbye_is_kept_in_the_transcript(self):
        call = self._call()
        reply = call.turn("Bye!")
        self.assertEqual(call.history[-2:], [{"role": "user", "content": "Bye!"},
                                             {"role": "assistant", "content": reply}])
        self.assertEqual([e["tool"] for e in call.events], ["end_call"])

    def test_plain_goodbyes_end_the_call(self):
        for said in ("That is all, bye!", "Ok thanks, bye bye", "Theek hai, bye", "Goodbye", "Good bye.",
                     "That's all, thank you. Bye-bye!", "That’s it, bye", "Dhanyavaad, alvida",
                     "ठीक है, बाय।"):
            with self.subTest(said=said):
                call = self._call()
                call.history.append({"role": "assistant", "content": "You are booked for Tuesday."})
                call.turn(said)
                self.assertTrue(call.ended)

    def test_yes_and_goodbye_to_a_question_is_not_dropped(self):
        """"Shall I book it?" "Okay, bye" is a yes: hanging up would lose the booking."""
        asked = "So that is Tuesday at four for a cleaning. Shall I book it?"
        for said in ("Okay, bye", "Ok thanks, bye", "Alright, bye bye", "Theek hai, bye",
                     "Ji, bye", "ठीक है, बाय"):
            with self.subTest(said=said):
                call = self._call()
                call.history.append({"role": "assistant", "content": asked})
                self.assertEqual(call.turn(said), QUESTION)
                self.assertFalse(call.ended)
        call = self._call()
        call.history.append({"role": "assistant", "content": asked})
        call.turn("That is all, bye!")
        self.assertTrue(call.ended)

    def test_anything_more_goes_to_the_model(self):
        for said in ("Before I say bye, what are your hours?", "Tuesday at four works, bye",
                     "Yes, that's right, bye", "It is, bye", "That is, bye", "That's all I know about it", "That is all", "Thanks",
                     "No, not bye", "Is that all? Bye", "Good", "", "!",
                     "Bye the way, do you do braces", "Goodbye to my old dentist",
                     "That's all I know, but it hurts, bye", "Bye. Wait, what time do you open",
                     "Bas itna hi", "Rakhta hoon"):
            with self.subTest(said=said):
                call = self._call()
                self.assertEqual(call.turn(said), QUESTION)
                self.assertFalse(call.ended)

    def test_personas_without_a_goodbye_line_are_unchanged(self):
        for persona in ("outbound_sales", "interview_coach"):
            with self.subTest(persona=persona):
                call = self._call(persona)
                self.assertEqual(call.turn("That is all, bye!"), QUESTION)
                self.assertFalse(call.ended)


if __name__ == "__main__":
    unittest.main()
