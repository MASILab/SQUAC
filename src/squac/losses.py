import torch
from torch import nn
from torch.nn import functional as F


class PatchNCELoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(reduction="none")
        self.temperature = temperature

    def forward(self, query_feature, positive_feature, negative_feature):
        B, C, N = query_feature.shape

        l_positive = (query_feature * positive_feature).sum(dim=1)[:, :, None]
        l_negative = torch.bmm(query_feature.permute(0, 2, 1), negative_feature)

        logits = torch.cat((l_positive, l_negative), dim=2) / self.temperature

        predictions = logits.flatten(0, 1)
        targets = torch.zeros(B * N, dtype=torch.long).to(query_feature.device)
        return self.ce_loss(predictions, targets).mean()
    


class ReLULoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
    
    def forward(self, t1, t2, pd):
        return torch.mean(torch.relu(t2 - t1)) + torch.mean(torch.relu(t1 - pd)) + torch.mean(torch.relu(t2 - pd))

class LinearT1PDLoss(nn.Module):
    """L2 between z-scored 1/T1 and 1/PD in brain parenchyma (no fitted coefficients).

    Parenchyma = voxels inside the brain (maps are 0 outside) excluding CSF, approximated
    here by T1 < t1_max. Equivalent to 2·(1 − Pearson(1/T1, 1/PD)) over those voxels.
    """

    def __init__(self, t1_min=0.1, t1_max=2.5, pd_min=0.05, eps=1e-6):
        super().__init__()
        self.t1_min, self.t1_max, self.pd_min, self.eps = t1_min, t1_max, pd_min, eps

    def forward(self, t1, pd):
        m = (t1 > self.t1_min) & (t1 < self.t1_max) & (pd > self.pd_min)
        if m.sum() < 10:
            return t1.new_zeros(())
        r1, inv_pd = 1.0 / t1[m], 1.0 / pd[m]
        z = lambda x: (x - x.mean()) / (x.std(unbiased=False) + self.eps)
        return torch.mean((z(r1) - z(inv_pd)) ** 2)
    

class ThetaNCELoss(nn.Module):
    """InfoNCE on contrast codes from two slices of the same scan session.

    For subject b and contrast c (slice A), the positive is the same contrast in slice B
    (same acquisition, different anatomy); the negatives are the other contrasts of the
    same subject in slice B (same anatomy, different acquisition). Other subjects are never
    negatives, since they may share the protocol. Codes are L2-normalized (cosine
    similarity); invalid contrasts are masked out.
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, theta_a, theta_b, valid):
        """theta_a, theta_b: [B, C, D]; valid: [B, C] bool (present in both slices)."""
        za = F.normalize(theta_a, dim=-1)
        zb = F.normalize(theta_b, dim=-1)
        logits = torch.einsum("bcd,bkd->bck", za, zb) / self.temperature  # [B, C, C]
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        rows = valid & (valid.sum(dim=1, keepdim=True) >= 2)  # need >= 1 negative
        if not rows.any():
            return theta_a.new_zeros(())
        target = torch.arange(logits.shape[1], device=logits.device).expand(logits.shape[0], -1)
        return F.cross_entropy(logits[rows], target[rows])
