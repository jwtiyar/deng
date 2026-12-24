import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from server.audio import load_whisper


BUNDLED_TOKENIZER = (
    Path(__file__).resolve().parents[1]
    / "server"
    / "assets"
    / "whisper-multilingual-tokenizer.json"
)


def write_matching_vocabulary(checkpoint):
    vocab = Tokenizer.from_file(str(BUNDLED_TOKENIZER)).get_vocab()
    ordered = [token for token, _ in sorted(vocab.items(), key=lambda item: item[1])]
    (checkpoint / "vocabulary.json").write_text(json.dumps(ordered), encoding="utf-8")


class OfflineAudioTests(unittest.TestCase):
    @patch("tokenizers.Tokenizer.from_pretrained")
    @patch("faster_whisper.WhisperModel")
    def test_load_whisper_uses_bundled_tokenizer_and_local_files_only(
        self,
        model_class,
        from_pretrained,
    ):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            write_matching_vocabulary(checkpoint)
            (checkpoint / "config.json").write_text("{}", encoding="utf-8")
            (checkpoint / "model.bin").write_bytes(b"model")
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
                load_whisper(checkpoint)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

            kwargs = model_class.call_args.kwargs
            self.assertIs(kwargs["local_files_only"], True)
            payload = kwargs["files"]["tokenizer.json"]
            self.assertIsInstance(payload, bytes)
            tokenizer = Tokenizer.from_buffer(payload)
            self.assertEqual(len(tokenizer.get_vocab()), 51_865)
            from_pretrained.assert_not_called()

    @patch("tokenizers.Tokenizer.from_pretrained")
    @patch("faster_whisper.WhisperModel")
    def test_bundled_tokenizer_rejects_a_mismatched_checkpoint_vocabulary(
        self,
        model_class,
        from_pretrained,
    ):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            (checkpoint / "vocabulary.json").write_text('["different"]', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_whisper(checkpoint)

            model_class.assert_not_called()
            from_pretrained.assert_not_called()


if __name__ == "__main__":
    unittest.main()
