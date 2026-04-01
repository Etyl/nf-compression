import torch


class QuantileClipper:
    def __init__(self, parameters, history_length, quantile, device='cuda'):
        self.parameters = list(parameters)
        self.history_length = history_length
        self.quantile = quantile

        # Pre-allocate the history buffer purely on the GPU
        self.grad_norm_history = torch.zeros(history_length, device=device)
        # Use a standard Python integer to track steps (no sync required for CPU counters)
        self.step_idx = 0

    @torch.no_grad()
    def step(self):
        grads = [p.grad.detach() for p in self.parameters if p.grad is not None]
        if not grads:
            return

        # 1. Compute total norm purely on GPU
        # Stacking the individual norms prevents sequential kernel launches
        norms = torch.stack([g.float().norm() for g in grads])
        total_norm = torch.linalg.vector_norm(norms)

        # 2. Update history buffer directly on GPU (Circular buffer)
        idx = self.step_idx % self.history_length
        self.grad_norm_history[idx] = total_norm
        self.step_idx += 1

        if self.step_idx < self.history_length:
            return

        # 3. Calculate clip value using only the filled portion of the history
        num_elements = min(self.step_idx, self.history_length)
        valid_history = self.grad_norm_history[:num_elements]
        clip_value = torch.quantile(valid_history, self.quantile)

        # 4. Unconditional clipping coefficient (Avoids the `if` statement sync)
        # If total_norm <= clip_value, the division is >= 1.0.
        # torch.clamp enforces a maximum of 1.0, acting as a no-op multiplier.
        clip_coef = torch.clamp(clip_value / (total_norm + 1e-6), max=1.0)

        # 5. Apply the multiplier unconditionally
        for g in grads:
            g.mul_(clip_coef)