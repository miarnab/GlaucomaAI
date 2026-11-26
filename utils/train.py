from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def train_model(model, train_loader, device, epochs=10, model_path="model.pth"):
    weights = torch.tensor([1.0, 2.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(epochs):
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")

    torch.save(model.state_dict(), model_path)

if __name__ == "__main__":
    import torch
    from utils.dataset import get_data_loaders
    from models.resnet import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = get_data_loaders(
        ROOT_DIR / "data" / "train",
        ROOT_DIR / "data" / "val",
    )

    # Print class_to_idx mapping
    print("class_to_idx:", train_loader.dataset.class_to_idx)

    model = get_model().to(device)

    train_model(model, train_loader, device, epochs=10, model_path=ROOT_DIR / "model.pth")
