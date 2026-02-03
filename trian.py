import torch
from torch.utils.data import DataLoader
from model import SimpleCNN
from data import get_mnist

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleCNN().to(device)

    dataset = get_mnist(train=True)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(5):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1} done")

    torch.save(model.state_dict(), "cnn_mnist.pth")

if __name__ == "__main__":
    train()
