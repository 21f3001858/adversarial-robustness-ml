def test(model, test_loader):
    model.eval()
    correct = 0

    import torch
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()

    return correct / len(test_loader.dataset)