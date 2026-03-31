import torch
from torch.optim.lr_scheduler import LRScheduler


class AdaptiveLRScheduler(LRScheduler):
    def __init__(self, optimizer, last_epoch=-1):
        self.last_grads = {}
        self.last_grad_norms = {}
        self.beta = 0.9
        self.gamma = 0.05
        self.phi = -0.1 # Target cosine sim
        self.params_cossim = {}
        super().__init__(optimizer, last_epoch)

    @torch.no_grad()
    def get_lr(self):

        group_lrs = []
        for group_id, param_group in enumerate(self.optimizer.param_groups):
            dot_prod = torch.zeros(1, device=param_group["params"][0].device)
            grad_norm = torch.zeros(1, device=param_group["params"][0].device)

            for param_id, param in enumerate(param_group["params"]):
                if param.grad is None:
                    continue

                grad = param.grad.detach().float()

                name = f"{group_id}_{param_id}"
                last_grad = self.last_grads.get(name)

                grad_norm += torch.sum(grad**2)
                if last_grad is not None:
                    dot_prod += torch.sum(grad * last_grad)

                self.last_grads[name] = grad

            grad_norm = torch.sqrt(grad_norm)
            last_grad_norm = self.last_grad_norms.get(group_id)
            if last_grad_norm is None:
                group_gamma = 1.0
            else:
                cossim = dot_prod / (grad_norm * last_grad_norm + 1e-8)
                group_gamma = 1.0 + self.gamma * (cossim - self.phi)
            self.last_grad_norms[group_id] = grad_norm

            group_lrs.append(group_gamma * param_group["lr"])

        return group_lrs
