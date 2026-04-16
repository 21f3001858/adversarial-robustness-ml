def train(model, train_loader, optimizer, loss_fn, epochs=3):
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0

        for data, target in train_loader:
            optimizer.zero_grad()

            output = model(data)
            loss = loss_fn(output, target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")