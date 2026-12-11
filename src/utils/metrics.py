import torch


def metrics(truth, prediction):
    error = prediction.clamp(0, 1) - truth
    healthy = truth == 1
    return dict(
        rmse=error.square().mean().sqrt().item(), mae=error.abs().mean().item(),
        health_mae=error[healthy].abs().mean().item(),
        degrad_rmse=error[~healthy].square().mean().sqrt().item(),
        asymmetric_score=torch.where(error > 0, (error / .10).expm1(), (-error / .13).expm1()).mean().item(),
    )
