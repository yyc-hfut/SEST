import torch
import torch.nn as nn


class CCCLoss(nn.Module):
    def __init__(self, beta=0.5, eps=1e-8):
        super(CCCLoss, self).__init__()
        self.beta = beta
        self.eps = eps

    def forward(self, y_true, y_pred):
        mean_true = torch.mean(y_true)
        mean_pred = torch.mean(y_pred)
        var_true = torch.var(y_true, unbiased=False)
        var_pred = torch.var(y_pred, unbiased=False)
        covariance = torch.mean((y_true - mean_true) * (y_pred - mean_pred))
        numerator = 2 * covariance
        denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
        ccc = numerator / (denominator + self.eps)
        return (1 - ccc) * self.beta
