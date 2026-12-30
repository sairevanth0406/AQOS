import unittest
from aqos import core
from aqos.workload_features import SIGNALS, measure


class WorkloadTests(unittest.TestCase):
    def test_history_and_budget(self):
        a = core.analyze("Explain this Python function in 90 tokens", limit=32,
                         history=[{"role":"user","content":"hi"}])
        self.assertEqual(set(a["signals"]),set(SIGNALS))
        self.assertEqual(a["signals"]["history_bytes"],2)
        self.assertEqual(a["signals"]["requested_tokens"],32)
        self.assertEqual(a["signals"]["ambiguous_reference"],0)
        self.assertGreater(a["signals"]["code_cues"],0)
        self.assertGreater(a["signals"]["reasoning_cues"],0)
        self.assertTrue(core.analyze("Explain it")["signals"]["ambiguous_reference"])
        self.assertGreater(core.analyze("Calculate 2+2")["signals"]["math_cues"],0)

    def test_tokenizer_is_model_specific(self):
        class Tokenizer:
            def tokenize(self, data, add_bos):
                self.assert_no_bos = not add_bos
                return data.split()
        t = Tokenizer()
        self.assertEqual(measure(t,[{"content":"hello there"},{"content":"ఉదయం"}]),
                         dict(content_tokens=3,history_tokens=2,current_tokens=1))
        self.assertTrue(t.assert_no_bos)
