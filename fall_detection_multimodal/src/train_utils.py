import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stratified_split(x, y, test_size=0.2, seed=42):
    generator = torch.Generator().manual_seed(seed)
    y_tensor = torch.tensor(y)
    train_indices = []
    val_indices = []

    for label in sorted(set(y.tolist())):
        indices = torch.where(y_tensor == int(label))[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        val_count = max(1, int(round(len(indices) * test_size)))
        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())

    return x[train_indices], x[val_indices], y[train_indices], y[val_indices]


def train_classifier(model, train_loader, val_loader, epochs, lr, device):
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        val_acc, report = evaluate_classifier(model, val_loader, device)
        print(f"epoch={epoch:03d} train_loss={total_loss / len(train_loader.dataset):.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print("Best validation accuracy:", round(best_val_acc, 4))
    print(report)
    return model


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    model.eval()
    preds = []
    labels = []
    for x, y in loader:
        logits = model(x.to(device))
        pred = logits.argmax(dim=1).cpu().numpy().tolist()
        preds.extend(pred)
        labels.extend(y.numpy().tolist())
    correct = sum(int(p == y) for p, y in zip(preds, labels))
    acc = correct / max(1, len(labels))
    report = binary_report(labels, preds)
    return acc, report


def binary_report(labels, preds):
    lines = ["class      precision  recall  f1-score  support"]
    for class_id, name in [(0, "non_fall"), (1, "fall")]:
        tp = sum(1 for y, p in zip(labels, preds) if y == class_id and p == class_id)
        fp = sum(1 for y, p in zip(labels, preds) if y != class_id and p == class_id)
        fn = sum(1 for y, p in zip(labels, preds) if y == class_id and p != class_id)
        support = sum(1 for y in labels if y == class_id)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        lines.append(f"{name:<10} {precision:9.3f} {recall:7.3f} {f1:9.3f} {support:8d}")
    return "\n".join(lines)
