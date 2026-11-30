import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional

from Config import device as default_device

#----------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------

def loss_MSE(outputs_0, outputs_1, labels):
    """Pairwise loss: the predicted time difference of the two pair members against the label."""
    return torch.mean((outputs_0 - outputs_1 - labels) ** 2)

#----------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------

def plot_and_save_loss(
    train_loss: torch.tensor,
    val_loss: torch.tensor,
    name: str = 'loss_plot.png',
) -> None:
    """
    Plots and saves the training and validation loss curves.
    """
    # Convert tensors to numpy arrays (ensure they are on the CPU)
    train_loss = train_loss.cpu().detach().numpy()
    val_loss = val_loss.cpu().detach().numpy()

    epochs = np.arange(1, len(train_loss) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, np.log10(train_loss.astype('float32')), label = 'Training Loss', color='blue')
    plt.plot(epochs, np.log10(val_loss.astype('float32')), label = 'Validation Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig(name)
    plt.close()

#----------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------

def train_loop(
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    EPOCHS: int = 75,
    model_name: str = 'model',
    model_dir: str = './Trained_Models',
    figure_dir:  str = './figures',
    test_tensor: Optional[torch.Tensor] = None,
    device: torch.device = default_device,
    *,
    metadata: dict
):
    """
    Pairwise training loop of any model of Models.build_model, with optional test-time inference.
    Each batch holds pairs (N, F, 2): the model times each member, the loss compares the difference.

    Returns (numpy): with test_tensor, (test_preds (EPOCHS, N_test), val_predictions (EPOCHS, N_val, 2));
    without it, val_predictions only. The loss curves are saved to figure_dir as {model_name}_loss_plot.png;
    the weights and their metadata (the dict build_model and Inference.py read) to model_dir.
    """
    start_time = time.time()
    model.to(device)

    has_test = test_tensor is not None
    if has_test:
        test_tensor = test_tensor.to(device)
        test_preds = torch.zeros((EPOCHS, test_tensor.shape[0]), device=device)

    train_loss_list = torch.zeros(EPOCHS, device=device)
    val_loss_list = torch.zeros(EPOCHS, device=device)
    val_predictions = torch.zeros((EPOCHS, len(val_loader.dataset), 2), device=device)

    # ---------------- Training loop ---------------- #
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_MSE(model(inputs[..., 0]), model(inputs[..., 1]), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_epoch_loss = running_loss / max(1, len(train_loader))
        train_loss_list[epoch] = train_epoch_loss

        # ---------------- Validation & Test ---------------- #
        model.eval()
        with torch.no_grad():
            if has_test:
                test_preds[epoch, :] = model(test_tensor).squeeze()

            val_running = 0.0
            start_idx = 0
            for v_inputs, v_labels in val_loader:
                v_inputs, v_labels = v_inputs.to(device), v_labels.to(device)
                v0, v1 = model(v_inputs[..., 0]), model(v_inputs[..., 1])
                val_running += loss_MSE(v0, v1, v_labels).item()

                bsz = v0.shape[0]
                val_predictions[epoch, start_idx:start_idx + bsz, 0] = v0.squeeze()
                val_predictions[epoch, start_idx:start_idx + bsz, 1] = v1.squeeze()
                start_idx += bsz

            val_epoch_loss = val_running / max(1, len(val_loader))
            val_loss_list[epoch] = val_epoch_loss

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            os.makedirs(figure_dir, exist_ok = True)
            plot_and_save_loss(train_loss_list[:epoch + 1], val_loss_list[:epoch + 1], name = os.path.join(figure_dir, f'{model_name}_loss_plot.png'))
            print(f'EPOCH {epoch + 1}: LOSS train {train_epoch_loss:.6f}')
            print(f'LOSS val {val_epoch_loss:.6f}')

    print(f'Training time {time.time() - start_time} seconds')

    # Save model weights and the metadata needed to rebuild the model and preprocessing at inference time
    os.makedirs(model_dir, exist_ok = True)
    torch.save(model.state_dict(), os.path.join(model_dir, f'{model_name}'))
    with open(os.path.join(model_dir, f'{model_name}.json'), 'w') as f:
        json.dump(metadata, f, indent = 2)

    if has_test:
        return test_preds.cpu().numpy(), val_predictions.cpu().numpy()
    return val_predictions.cpu().numpy()
