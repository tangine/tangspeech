import unittest
from types import SimpleNamespace as Item

from voice import diarizer, split_part


class DiarizationTests(unittest.TestCase):
    def setUp(self):
        words = [Item(start=0, end=.7, word="일정"),
                 Item(start=.7, end=.9, word=" 네"),
                 Item(start=.9, end=2, word=" 내일")]
        self.part = Item(text="일정 네 내일", words=words, start=0, end=2)

    def test_short_reply_and_return(self):
        turns = [Item(start=w.start, end=w.end, speaker=i % 2)
                 for i, w in enumerate(self.part.words)]
        rows = split_part(self.part, turns)
        self.assertEqual([r["speaker"] for r in rows], ["speaker_A", "speaker_B", "speaker_A"])
        self.assertEqual(rows[1], dict(start_ms=700, end_ms=900, text="네", speaker="speaker_B"))

    def test_uncertainty(self):
        for turns in ([], [Item(start=0, end=2, speaker=i) for i in (0, 1)],
                      [Item(start=0, end=.01, speaker=0)]):
            self.assertEqual(split_part(self.part, turns),
                             [dict(start_ms=0, end_ms=2000, speaker="unknown", text=self.part.text)])
        self.part.words = None
        self.assertEqual(split_part(self.part, [Item(start=0, end=2, speaker=1)])[0]["text"],
                         self.part.text)

    def test_missing_models(self):
        from unittest.mock import MagicMock
        root = MagicMock()
        file = root.__truediv__.return_value
        file.exists.return_value = False
        self.assertIsNone(diarizer(root))
        file.exists.return_value = True
        file.is_file.return_value = False
        with self.assertRaises(ValueError):
            diarizer(root)
