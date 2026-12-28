"""SentencePiece tokenization with the label IDs used by the CTC and decoder heads."""

from pathlib import Path

import sentencepiece as spm


class Vocabulary:
    def __init__(self, lang):
        if lang not in ("es", "fr"):
            raise ValueError("Expected language 'es' or 'fr'.")

        prefix = Path(__file__).parent / "tokenizer" / lang / f"subword_{lang}"
        self.spm = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
        lines = prefix.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
        self.ids = {piece: int(index) for piece, index in map(str.split, lines)}

        # The training dictionary reserves 0 for the CTC blank. Its IDs differ
        # from the indices in the SentencePiece model.
        self.token_list = ["<blank>", *self.ids, "<eos>"]
        self.unk_id = self.ids["<unk>"]

    def __len__(self):
        return len(self.token_list)

    def encode(self, text):
        pieces = self.spm.encode(text, out_type=str)
        return [self.ids.get(piece, self.unk_id) for piece in pieces]

    def decode(self, ids):
        text = "".join(self.token_list[i] for i in ids if i != -1)
        text = text.replace("<space>", " ").replace("▁", " ")
        return text.replace("<eos>", "").replace(" #", "").strip()
