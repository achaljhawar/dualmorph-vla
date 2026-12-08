def train_step(model, batch):
    loss = model(batch)
    # ruleid: no-host-sync-in-train-step
    print(loss.item())
    # ruleid: no-host-sync-in-train-step
    v = float(loss)
    return loss


def log(loss):
    # ok: no-host-sync-in-train-step
    return loss.item()
