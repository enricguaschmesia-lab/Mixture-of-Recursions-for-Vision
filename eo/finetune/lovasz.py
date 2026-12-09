"""The Lovász-softmax loss (Berman, Rannen Triki and Blaschko, CVPR 2018), for Route C's head (Paper C flagship 2, A1;
docs/plans/paper_c_rl.md §5, "A1"). `.venv`; pure torch.

A copy of the authors' reference `lovasz_softmax_flat` and `lovasz_grad` (github.com/bermanmaxim/LovaszSoftmax,
pytorch/lovasz_losses.py), with `classes="present"` (the reference's default) and per_image=False (the reference's
default: the whole batch's pixels flattened). Only the `Variable` wrappers of 2018's torch are gone, and lovasz_grad
keeps the input's dtype instead of casting to fp32 (identical in training, which runs it in fp32).

For each class c present among the scored pixels' labels: the errors |1[y = c] - p_c| sorted in decreasing order, dotted
with the gradient of the Lovász extension of the Jaccard loss at the sorted ground truth. The loss is the mean over the
present classes. On hard one-hot predictions it equals 1 - the mean over those classes of the Jaccard index (gate RL19).

`lovasz_softmax(logits, labels, ignore)` takes (B, C, H, W) logits and (B, H, W) labels, softmaxes over all C channels
(the same probabilities the CE reads), drops the pixels labelled `ignore`, and flattens.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """The gradient of the Lovász extension w.r.t. the sorted errors (the reference's `lovasz_grad`)."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)         # the reference casts to .float(); gt_sorted is already the
    union = gts + (1 - gt_sorted).cumsum(0)          # probabilities' dtype here (fp32 in training, fp64 in RL19)
    jaccard = 1.0 - intersection / union
    if p > 1:                                        # cover the 1-pixel case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_flat(probas: torch.Tensor, labels: torch.Tensor, classes="present",
                        sort: bool = True) -> torch.Tensor:
    """The reference's `lovasz_softmax_flat`: probas (P, C) class probabilities, labels (P,) in 0..C-1.
    `sort=False` is gate RL19's control only: the errors dotted in pixel order, which is not the loss."""
    if probas.numel() == 0:
        return probas * 0.0                          # only void pixels: a zero that keeps the graph
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ("all", "present") else classes
    for c in class_to_sum:
        fg = (labels == c).to(probas.dtype)
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = probas[:, 0] if C == 1 else probas[:, c]
        errors = (fg - class_pred).abs()
        if sort:
            errors_sorted, perm = torch.sort(errors, 0, descending=True)
            fg_sorted = fg[perm]
        else:
            errors_sorted, fg_sorted = errors, fg
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    if not losses:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()


def flatten(probas: torch.Tensor, labels: torch.Tensor, ignore: Optional[int]):
    """(B, C, H, W), (B, H, W) -> (P, C), (P,) over the pixels not labelled `ignore` (the reference's flatten_probas)."""
    B, C, H, W = probas.shape
    probas = probas.permute(0, 2, 3, 1).reshape(-1, C)
    labels = labels.reshape(-1)
    if ignore is None:
        return probas, labels
    valid = labels != ignore
    return probas[valid], labels[valid]


def lovasz_softmax(logits: torch.Tensor, labels: torch.Tensor, ignore: Optional[int] = None,
                   sort: bool = True) -> torch.Tensor:
    """Route C's Lovász term: softmax over all channels, the void pixels dropped, the batch flattened, classes present."""
    probas = F.softmax(logits, dim=1)
    p, y = flatten(probas, labels.long(), ignore)
    return lovasz_softmax_flat(p, y, classes="present", sort=sort)
