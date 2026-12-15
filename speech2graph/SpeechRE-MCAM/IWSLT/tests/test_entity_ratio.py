"""Focused tests for entity-ratio selection and text/speech alignment windows.

Run from the IWSLT project root with:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F


IWSLT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = IWSLT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "fairseq"))
sys.path.insert(0, str(IWSLT_ROOT))

from fairseq.models.transformer import TransformerEncoder
from fairseq_modules.models.wav2triplet_s2t import (
    NON_ENTITY_IDS,
    Wav2Vec2Seq2SeqModModelRE,
)


class EntityRatioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Bypass heavyweight pretrained model construction; test the actual
        # methods on the model class with only nn.Module state initialized.
        cls.model = Wav2Vec2Seq2SeqModModelRE.__new__(Wav2Vec2Seq2SeqModModelRE)
        nn.Module.__init__(cls.model)
        cls.model.entity_ratio = 0.3

    def test_training_mask_selects_30_percent_of_valid_tokens(self):
        self.model.train()
        tokens = torch.tensor([
            [0, 101, 102, 103, 1, 104, 105, 2, 50268, 106],
            [0, 201, 202, 1, 2, 50270, 203, 1, 1, 1],
            [0, 1, 2, 50268, 50269, 50270, 1, 1, 1, 1],
        ])

        mask = self.model.get_entity_mask(tokens)
        excluded = torch.tensor(NON_ENTITY_IDS, device=tokens.device)
        valid = ~torch.isin(tokens, excluded)
        expected_counts = (valid.sum(dim=1).float() * 0.3).round().long()

        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.shape, tokens.shape)
        self.assertTrue(torch.equal(mask.sum(dim=1), expected_counts))
        self.assertFalse(mask[~valid].any().item())

    def test_marker_based_get_entity_pos_marks_only_interior(self):
        tokens = torch.tensor([[50268, 41, 42, 50269, 1, 50268, 43, 50269]])
        mask = self.model.get_entity_pos(tokens, start_id=50268, end_id=50269)
        expected = torch.tensor([[False, True, True, False, False, False, True, False]])
        self.assertTrue(torch.equal(mask, expected))

    def test_alignment_uses_entity_mask_and_limits_speech_window(self):
        # T x B x C and S x B x C, with lengths chosen for clear window bounds.
        speech = torch.arange(16, dtype=torch.float32).reshape(8, 1, 2)
        text = (torch.arange(8, dtype=torch.float32).reshape(4, 1, 2) + 30)
        pad_mask_s = torch.zeros((1, 8), dtype=torch.bool)
        pad_mask_t = torch.zeros((1, 4), dtype=torch.bool)
        entity_mask = torch.tensor([[False, True, False, True]])
        captured = {}

        def compressor(keys, padding_mask):
            return keys[0].new_zeros((1, keys[0].size(1), keys[0].size(2)))

        def share_layers(features, padding_mask):
            return features

        def contra_loss(aligned_text, source_text, mask=None):
            captured["aligned_text"] = aligned_text
            return aligned_text.new_zeros(())

        original_softmax = F.softmax

        def capture_softmax(logits, *args, **kwargs):
            captured["alignment_probs"] = original_softmax(logits, *args, **kwargs)
            return captured["alignment_probs"]

        # Keep the production path that consumes entity_mask; its alternative
        # random-mask branch is tested separately by the entity-ratio test.
        with patch("random.random", return_value=1.0), patch(
            "torch.nn.functional.softmax", side_effect=capture_softmax
        ):
            mixed, mixed_with_speech, applied_mask, _, _ = (
                TransformerEncoder.Alignment_forward(
                    SimpleNamespace(),
                    speech=speech,
                    text=text,
                    pad_mask_s=pad_mask_s,
                    pad_mask_t=pad_mask_t,
                    entity_mask=entity_mask,
                    share_layer_forward=share_layers,
                    Rel_compressor=compressor,
                    Contra_loss=contra_loss,
                )
            )

        self.assertTrue(torch.equal(applied_mask, entity_mask))
        self.assertEqual(mixed.shape[0], text.shape[0] + 1)  # one soft prompt
        self.assertEqual(mixed_with_speech.shape, mixed.shape)

        # With len_s=8 and len_t=4: alpha=2, W=4. The production slices are
        # [0:4], [0:6], [0:8], [2:8] for the four text positions.
        expected_window = torch.tensor([[
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1, 1],
        ]], dtype=torch.bool)
        probs = captured["alignment_probs"]
        self.assertEqual(probs.shape, expected_window.shape)
        self.assertTrue(torch.all(probs.masked_select(~expected_window) == 0))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones((1, 4))))

        # Unselected text stays untouched; selected positions are replaced by
        # the speech-aligned text feature passed to the contrastive loss.
        actual_text = mixed_with_speech[1:].transpose(0, 1)
        aligned_text = captured["aligned_text"]
        original_text = text.transpose(0, 1)
        selected = entity_mask.unsqueeze(-1)
        self.assertTrue(torch.equal(actual_text[~selected.expand_as(actual_text)],
                        original_text[~selected.expand_as(original_text)]))
        self.assertTrue(torch.allclose(actual_text[selected.expand_as(actual_text)],
                                       aligned_text[selected.expand_as(aligned_text)]))


if __name__ == "__main__":
    unittest.main()
