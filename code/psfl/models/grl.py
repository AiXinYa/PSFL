"""Gradient Reversal Layer (Ganin & Lempitsky, 2015).

Forward: identity. Backward: multiply incoming gradient by -lambda.
Setting lambda = 0 yields the 'no_grl' ablation — the discriminator still
trains on its own loss, but no adversarial signal flows back into F.
"""

from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)
