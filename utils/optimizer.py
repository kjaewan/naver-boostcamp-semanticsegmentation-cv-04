import torch.optim as optim

def build_optimizer(opt_name: str, params, lr: float, weight_decay: float = 0.0, momentum: float = 0.9):
    opt_name = opt_name.lower()

    if opt_name == "adam":
        return optim.Adam(params=params, lr=lr, weight_decay=weight_decay)

    if opt_name == "adamw":
        return optim.AdamW(params=params, lr=lr, weight_decay=weight_decay)

    if opt_name == "sgd":
        return optim.SGD(params=params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)

    raise ValueError(f"Unknown optimizer preset: {opt_name}")
