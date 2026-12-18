"""Deterministic date-batched LSTM model and fit helpers."""
import random
import time

import numpy as np
import torch
from torch import nn


class DateBatchedLSTM(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        sequence, _ = self.lstm(inputs)
        final_output = self.dropout(sequence[:, -1, :])
        return self.linear(final_output).squeeze(-1)


def resolve_device(device=None):
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "LSTM runs require CUDA; pass device='cpu' only for unit tests"
            )
        return torch.device("cuda")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {resolved} is unavailable")
    return resolved


def seed_lstm(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _validate_batches(batches, name):
    X = np.asarray(batches["X"])
    y = np.asarray(batches["y"])
    if X.ndim != 4 or y.ndim != 2:
        raise ValueError(f"{name} batches must have X[date, stock, time, feature] and y[date, stock]")
    if X.shape[:2] != y.shape or X.shape[0] == 0:
        raise ValueError(f"{name} batch feature and target shapes do not match")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name} batches contain non-finite features or targets")
    return X, y


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_lstm(
    train_batches,
    validation_batches,
    config,
    seed,
    device=None,
    max_epochs=50,
    patience=5,
):
    """Fit one model, using one complete date cross-section per optimizer step."""
    device = resolve_device(device)
    X_train, y_train = _validate_batches(train_batches, "training")
    X_valid, y_valid = _validate_batches(validation_batches, "early-stopping")
    if X_train.shape[2:] != X_valid.shape[2:]:
        raise ValueError("training and early-stopping window shapes do not match")
    if X_train.shape[1] != X_valid.shape[1]:
        raise ValueError("training and early-stopping stock counts do not match")
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")

    seed_lstm(seed)
    model = DateBatchedLSTM(
        n_features=X_train.shape[-1],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.01
    )
    loss_fn = nn.MSELoss()
    train_x = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    train_y = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    valid_x = torch.as_tensor(X_valid, dtype=torch.float32, device=device)
    valid_y = torch.as_tensor(y_valid, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    epochs_used = 0
    _sync_if_cuda(device)
    start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        for date_idx in range(len(train_x)):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(train_x[date_idx])
            loss = loss_fn(prediction, train_y[date_idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("LSTM training loss became non-finite")
            loss.backward()
            optimizer.step()

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for date_idx in range(len(valid_x)):
                prediction = model(valid_x[date_idx])
                loss = loss_fn(prediction, valid_y[date_idx])
                if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
                    raise FloatingPointError(
                        "LSTM early-stopping predictions or loss became non-finite"
                    )
                validation_losses.append(float(loss.item()))
        validation_loss = float(np.mean(validation_losses))
        epochs_used = epoch + 1

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    _sync_if_cuda(device)
    fit_time_seconds = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("LSTM fit completed without a finite validation loss")
    model.load_state_dict(best_state)
    return model, {
        "epochs_used": epochs_used,
        "fit_time_seconds": fit_time_seconds,
        "best_validation_loss": best_loss,
    }


def predict_lstm(model, batches, device=None):
    device = resolve_device(device)
    X, _ = _validate_batches(batches, "prediction")
    model.eval()
    inputs = torch.as_tensor(X, dtype=torch.float32, device=device)
    predictions = []
    with torch.no_grad():
        for date_idx in range(len(inputs)):
            prediction = model(inputs[date_idx])
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("LSTM predictions became non-finite")
            predictions.append(prediction.detach().cpu().numpy())
    output = np.stack(predictions, axis=0)
    if not np.isfinite(output).all():
        raise FloatingPointError("LSTM predictions became non-finite")
    return output
