import unittest

from benchmarks import tokenizer_check


class FakeModel:
    def tokenize(self, data, add_bos):
        if add_bos:
            raise AssertionError("Content count must exclude BOS")
        return list(data)

    def generate(self, tokens):
        raise AssertionError("Unexpected inference")

    def create_chat_completion(self, messages, **kwargs):
        self.messages = messages
        yield from self.generate(list(range(50)))


class TokenizerCheck(unittest.TestCase):
    def test_capture_and_restore(self):
        model = FakeModel()
        history = [{"role": "user", "content": "X"}, {"role": "assistant", "content": "OK"}]
        case = dict(id="fixture", prompt="hi", context="abc", history=history, limit=12, difficulty=0)
        row = tokenizer_check.measure(model, case)
        self.assertEqual(model.messages, history + [{"role": "user", "content": "abc\n\nhi"}])
        self.assertEqual(row["content"], 10)
        self.assertEqual(row["overhead"], 40)
        self.assertEqual(row["total"], 62)
        self.assertEqual(row["margin"], 10 + 64 + 96 - 50)
        self.assertEqual(model.generate.__func__, FakeModel.generate)
        self.assertEqual(tokenizer_check.summary([row])["under"], 1)
        self.assertNotIn("messages", row)

    def test_missing_token_capture_rejected(self):
        model = FakeModel()
        model.create_chat_completion = lambda **kwargs: []
        with self.assertRaisesRegex(RuntimeError, "No token capture"):
            tokenizer_check.measure(model, dict(id="bad", prompt="abc", context="",
                                                limit=10, difficulty=0))
