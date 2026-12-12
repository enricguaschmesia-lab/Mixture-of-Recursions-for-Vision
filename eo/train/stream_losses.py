# eo/train/stream_losses.py
"""Per-stream training loss for Paper C Thread 1's mixture (`.venv` / `mor-eo`; eo/data/thread1_mix.py).

Every micro-batch of the mixture holds one stream, and the stream is read from its CONTENT, so the batch keeps its five
keys (a sixth would reach model.forward):
  * ben         BEN's ids (ben_vocab_nc: 81,188-81,208, its classes, BO_BEN and EO_BEN);
  * pastis, cloudsen12, kurosiwo   the task's BO_MAP token (eo/data/map_vocab.py);
  * mm5b        any of the map_vocab tag mm5b's three rows (MM-5B's L1, L2 and L3 tokens; Paper C's consistency
                thread, H-full), which no M arm writes;
  * temporal    no task id, and some sequence holds one image modality's BO twice (a location's dates);
  * single      no task id, every image modality at most once a sequence (a Major TOM scene).
Anything else would be "mixed", which the mixture never serves (gate T12).

The logged value is the micro-batch's mean CE over its labelled tokens, the quantity training.loss_per_microbatch
weighs equally: the loss compute_loss returns under that key, and otherwise that loss rescaled from HF's per-update
token count (num_items_in_batch) to the micro-batch's own. EOTrainer adds `loss_stream_<name>` to each training log
line: the mean over the window's micro-batches of that stream. Logging only; the loss is not changed.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

STREAM_NAMES = ("single", "temporal", "ben", "pastis", "cloudsen12", "kurosiwo", "mm5b", "mixed")
IMAGE_MODALITIES = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC")
TASK_TOKENS = {"pastis": "PASTIS", "cloudsen12": "CLOUDSEN12", "kurosiwo": "KUROSIWO"}
TASK_TAGS = {"mm5b": "mm5b"}        # a stream written behind a map_vocab tag: any of the tag's rows names it


def enabled(cfg) -> bool:
    return cfg is not None and cfg.get("dataset") == "thread1_mix"


class StreamClassifier:
    """Reads a micro-batch's stream from its input ids (module docstring)."""

    def __init__(self, vocab_size: int):
        from eo.data import ben_vocab_nc as B
        from eo.data import map_vocab as MV
        from eo.data import temporal_vocab_nc as TV
        lay = MV.for_total(int(vocab_size))
        self.ben = (int(B.BASE), int(B.EO_BEN))
        self.tasks = {name: int(lay.bo(tok)) for name, tok in TASK_TOKENS.items()}
        self.tagged = {name: torch.tensor([int(lay.bo(n)) for n in MV.TASK_TAGS[tag]], dtype=torch.long)
                       for name, tag in TASK_TAGS.items()}
        self.bos = [int(TV.get_modality(m).bo_id) for m in IMAGE_MODALITIES]

    @torch.no_grad()
    def flags(self, input_ids: torch.Tensor) -> Dict[str, bool]:
        ids = input_ids
        lo, hi = self.ben
        rows = [((ids >= lo) & (ids <= hi)).any()]
        rows += [(ids == t).any() for t in self.tasks.values()]
        rows += [torch.isin(ids, t.to(ids.device)).any() for t in self.tagged.values()]
        counts = torch.stack([(ids == b).sum(dim=1) for b in self.bos], dim=1)
        rows.append((counts > 1).any())
        vals = torch.stack(rows).tolist()
        return dict(zip(("ben",) + tuple(self.tasks) + tuple(self.tagged) + ("repeated",), (bool(v) for v in vals)))

    def classify(self, input_ids: torch.Tensor) -> str:
        f = self.flags(input_ids)
        hits = [k for k in ("ben",) + tuple(self.tasks) + tuple(self.tagged) if f[k]]
        if len(hits) > 1:
            return "mixed"
        if hits:
            return hits[0]
        return "temporal" if f["repeated"] else "single"


class StreamLosses:
    """Sums and counts of micro-batch mean losses per stream, drained into each training log line."""

    def __init__(self, vocab_size: int, device):
        self.classifier = StreamClassifier(vocab_size)
        self.device = device
        self.tot = {s: torch.tensor(0.0, device=device) for s in STREAM_NAMES}
        self.cnt = {s: torch.tensor(0.0, device=device) for s in STREAM_NAMES}

    @classmethod
    def from_cfg(cls, cfg, device) -> Optional["StreamLosses"]:
        if not enabled(cfg):
            return None
        return cls(int(cfg.model_config.vocab_size), device)

    @staticmethod
    def microbatch_mean(loss: torch.Tensor, labels: Optional[torch.Tensor], num_items_in_batch=None) -> torch.Tensor:
        """The micro-batch's mean CE over its labelled (shifted) positions, from the loss compute_loss returned."""
        loss = loss.detach().float()
        if num_items_in_batch is None or labels is None:
            return loss
        n = labels[:, 1:].ne(-100).sum()
        return loss * (torch.as_tensor(num_items_in_batch, device=loss.device).float() / n.clamp_min(1).float())

    def add(self, stream: str, value: torch.Tensor) -> None:
        self.tot[stream] = self.tot[stream] + value.to(self.tot[stream].device)
        self.cnt[stream] = self.cnt[stream] + 1

    def drain(self, gather) -> Dict[str, float]:
        out = {}
        for s in STREAM_NAMES:
            tot = gather(self.tot[s]).sum().item()
            cnt = gather(self.cnt[s]).sum().item()
            self.tot[s].zero_()                        # zero_(), as the per-modality drain (a nan must not stick)
            self.cnt[s].zero_()
            if cnt > 0:
                out[f"loss_stream_{s}"] = round(tot / cnt, 4)
        return out
