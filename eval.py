import torch
from cnn_model import SimpleCNN
from data import get_mnist, apply_filter

def accuracy(model, X, y):
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
    return (preds == y).float().mean().item()

def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("cnn_mnist.pth"))
    model.eval()

    test_data = get_mnist(train=False)

    for f in [None, "low", "high"]:
        X, y = apply_filter(test_data, f)
        acc = accuracy(model, X.to(device), y.to(device))
        print(f"{f or 'original'} accuracy: {acc:.4f}")

if __name__ == "__main__":
    evaluate()
