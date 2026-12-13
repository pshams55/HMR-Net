import torch
import torch.nn as nn
import torch.nn.functional as F


class SeesawLoss(nn.Module):
    def __init__(self, num_classes, p=0.8, q=2.0, eps=1e-2):
        super().__init__()
        self.p, self.q, self.eps = p, q, eps
        # index 0 = background (unused), 1..num_classes = foreground
        self.register_buffer("cum_samples", torch.zeros(num_classes + 1, dtype=torch.float))

    def forward(self, logits, labels):
        labels = labels.long()
        pos = labels > 0
        if self.training:
            self.cum_samples += torch.bincount(labels[pos], minlength=self.cum_samples.numel()).float()
        logits = logits.float()
        if pos.any():
            lp, yp = logits[pos], labels[pos]
            w = torch.ones_like(lp)
            if self.p > 0:
                n = self.cum_samples.clamp(min=1)
                ratio = n[None, :] / n[yp][:, None]                       # N_j / N_i
                w = w * torch.where(ratio < 1, ratio.pow(self.p), torch.ones_like(ratio))
            if self.q > 0:
                s = F.softmax(lp.detach(), dim=1)
                r = s / s.gather(1, yp[:, None]).clamp(min=self.eps)      # s_j / s_i
                w = w * torch.where(r > 1, r.pow(self.q), torch.ones_like(r))
            w[:, 0] = 1.0                                                  
            w.scatter_(1, yp[:, None], 1.0)                                
            logits = logits.clone()
            logits[pos] = lp + w.log()
        return F.cross_entropy(logits, labels)


_ACTIVE = {"loss": None}


def install():
    
    from torchvision.models.detection import roi_heads as rh

    if getattr(rh.fastrcnn_loss, "_hmr_wrapped", False):
        return
    orig = rh.fastrcnn_loss

    def fastrcnn_loss(class_logits, box_regression, labels, regression_targets):
        cls_loss, box_loss = orig(class_logits, box_regression, labels, regression_targets)
        if _ACTIVE["loss"] is not None:
            cls_loss = _ACTIVE["loss"](class_logits, torch.cat(labels, dim=0))
        return cls_loss, box_loss

    fastrcnn_loss._hmr_wrapped = True
    rh.fastrcnn_loss = fastrcnn_loss
