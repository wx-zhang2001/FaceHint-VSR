import torch

from facehint.losses import blur, hf_energy_loss


def test_hf_energy_loss_zero_for_identity_and_penalizes_smoothing():
    generator = torch.Generator().manual_seed(7)
    gt = torch.randn(4, 3, 32, 32, generator=generator)
    mask = torch.ones(4, 1, 32, 32)
    assert hf_energy_loss(gt, gt, mask).item() == 0
    smooth = blur(gt).requires_grad_(True)
    loss = hf_energy_loss(smooth, gt, mask)
    assert loss.item() > 0
    loss.backward()
    assert torch.isfinite(smooth.grad).all()
    assert smooth.grad.abs().sum().item() > 0


def test_hf_energy_loss_is_symmetric_and_handles_empty_mask():
    generator = torch.Generator().manual_seed(11)
    gt = torch.randn(2, 3, 32, 32, generator=generator)
    smooth = blur(gt)
    sharp = gt + 0.5 * (gt - blur(gt))
    mask = torch.ones(2, 1, 32, 32)
    assert hf_energy_loss(smooth, gt, mask).item() > 0
    assert hf_energy_loss(sharp, gt, mask).item() > 0
    empty = hf_energy_loss(smooth, gt, torch.zeros_like(mask))
    assert empty.item() == 0 and torch.isfinite(empty)


if __name__ == "__main__":
    test_hf_energy_loss_zero_for_identity_and_penalizes_smoothing()
    test_hf_energy_loss_is_symmetric_and_handles_empty_mask()
    print("hf-energy tests passed")
