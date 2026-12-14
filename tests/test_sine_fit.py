import pytest
import torch

from sine_fit import cubic_features, fit_sine


def test_cubic_features_include_powers_in_coefficient_order() -> None:
    x = torch.tensor([-2.0, 0.0, 2.0])
    expected = torch.tensor(
        [[1.0, -2.0, 4.0, -8.0], [1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 4.0, 8.0]]
    )
    torch.testing.assert_close(cubic_features(x), expected)


def test_training_reduces_squared_error_and_approximates_sine() -> None:
    result = fit_sine()
    assert result.final_loss < result.initial_loss * 0.01

    x = torch.tensor([-torch.pi / 2, 0.0, torch.pi / 2])
    predictions = cubic_features(x) @ torch.tensor(result.coefficients)
    torch.testing.assert_close(predictions, x.sin(), atol=0.08, rtol=0)


def test_seed_reproduces_fit() -> None:
    first = fit_sine(steps=20, seed=7)
    second = fit_sine(steps=20, seed=7)
    assert first.coefficients == pytest.approx(second.coefficients)
