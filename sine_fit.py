"""Fit a cubic polynomial to sin(x) using PyTorch tensors on the CPU."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FitResult:
    coefficients: tuple[float, float, float, float]
    initial_loss: float
    final_loss: float


def cubic_features(x: Tensor) -> Tensor:
    """Return one row of [1, x, x², x³] for each input."""
    return torch.stack((torch.ones_like(x), x, x.square(), x.pow(3)), dim=1)


def fit_sine(
    *, steps: int = 2000, learning_rate: float = 1e-6, seed: int = 0
) -> FitResult:
    """Fit the polynomial and report the loss before and after training."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.linspace(-torch.pi, torch.pi, 2000, device="cpu", dtype=torch.float32)
    target = x.sin()
    features = cubic_features(x)
    weights = torch.randn(4, generator=generator, device="cpu", dtype=x.dtype)

    residuals = features @ weights - target
    initial_loss = residuals.square().sum().item()
    for _ in range(steps):
        gradient = 2.0 * (features.T @ residuals)
        weights = weights - learning_rate * gradient
        residuals = features @ weights - target

    a, b, c, d = weights.tolist()
    return FitResult((a, b, c, d), initial_loss, residuals.square().sum().item())


def main() -> None:
    result = fit_sine()
    a, b, c, d = result.coefficients
    print(f"Loss: {result.initial_loss:.4f} -> {result.final_loss:.4f}")
    print(f"y = {a:.6f} {b:+.6f} x {c:+.6f} x^2 {d:+.6f} x^3")


if __name__ == "__main__":
    main()
