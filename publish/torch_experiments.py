"""Optional PyTorch CPU checks. Requires torch; no model download.
Run alongside tiny_cpu.py: python torch_experiments.py
Matches the educational decoder, not any production model architecture.
"""
import torch
from tiny_cpu import E, W1, transformer

torch.set_default_dtype(torch.float64)
x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
y = x.transpose(1, 2)
assert y.stride() == (12, 1, 4)
assert x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()
assert x[1, 2, 3] == y[1, 3, 2] == 23
assert x.numel() * x.element_size() == 96
try:
    y.view(-1)
except RuntimeError:
    pass
else:
    raise AssertionError('This transpose cannot be flattened as a view')
flat = y.reshape(-1)
assert flat.untyped_storage().data_ptr() != y.untyped_storage().data_ptr()

A = torch.tensor([[1., 0., 1.], [0., 1., -1.]])
linear = torch.nn.Linear(3, 2, bias=False)
with torch.no_grad():
    linear.weight.copy_(A)
assert torch.equal(linear(torch.tensor([[1., 2., 3.]])), torch.tensor([[4., -1.]]))


def run(ids):
    e = torch.tensor(E, dtype=torch.float64)
    w = torch.tensor(W1, dtype=torch.float64)
    x = e[ids] + torch.tensor([[0, t / 10, 0, -t / 10] for t in range(len(ids))])
    ln = lambda a: torch.nn.functional.layer_norm(a, (4,), eps=1e-5)
    n = ln(x)
    scores = (n @ n.T) / 2
    mask = torch.ones(len(ids), len(ids), dtype=torch.bool).triu(1)
    weights = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1)
    r = x + weights @ n
    h = r + torch.relu(ln(r) @ w) @ (w.T / 4)
    return ln(h) @ e.T


with torch.inference_mode():
    for ids in ([0], [0, 1, 2], [0, 1, 3], [3, 2, 1, 0]):
        expected = torch.tensor(transformer(ids)['logits'])
        torch.testing.assert_close(run(list(ids)), expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(run([0, 1, 2])[:2], run([0, 1, 3])[:2])
print('PyTorch CPU checks passed:', torch.__version__)
