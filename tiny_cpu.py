"""Module 1: deterministic, untrained CPU teaching decoder. No dependencies.
Run: python tiny_cpu.py
This is a correctness reference, not a benchmark or a trained language model.
"""
import json
import math

E = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]]
W1 = [[1, 0, -1, 0], [0, 1, 0, -1], [1, -1, 0, 0], [0, 0, 1, -1]]


def transpose(a):
    return [list(col) for col in zip(*a)]


def matmul(a, b):
    if not a or not b or not a[0] or not b[0]:
        raise ValueError('Nonempty rank-2 arrays required')
    if any(len(r) != len(a[0]) for r in a) or any(len(r) != len(b[0]) for r in b):
        raise ValueError('Ragged matrix')
    if len(a[0]) != len(b):
        raise ValueError('Inner dimensions must match')
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def add(a, b):
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError('Residual shapes must agree')
    return [[x + y for x, y in zip(r, s)] for r, s in zip(a, b)]


def softmax(x):
    if not x or not math.isfinite(max(x)):
        raise ValueError('At least one finite score required; +inf is unsupported')
    m = max(x)
    e = [math.exp(v - m) for v in x]
    return [v / sum(e) for v in e]


def norm(a):
    out = []
    for row in a:
        mu = sum(row) / len(row)
        var = sum((x - mu) ** 2 for x in row) / len(row)
        out.append([(x - mu) / math.sqrt(var + 1e-5) for x in row])
    return out


def offset(indices, strides, storage_offset=0):
    if len(indices) != len(strides):
        raise ValueError('One stride per index required')
    return storage_offset + sum(i * s for i, s in zip(indices, strides))


def transformer(ids):
    if not ids or any(not isinstance(i, int) or not 0 <= i < 4 for i in ids):
        raise ValueError('Use a nonempty list of IDs from 0 to 3')
    emb = [E[i][:] for i in ids]
    pos = [[0, t / 10, 0, -t / 10] for t in range(len(ids))]
    x = add(emb, pos)
    n = norm(x)
    # All attention projections are identity, so Q = K = V = n.
    scores = [[v / 2 for v in row] for row in matmul(n, transpose(n))]
    masked = [[v if j <= i else -math.inf for j, v in enumerate(row)]
              for i, row in enumerate(scores)]
    weights = [softmax(row) for row in masked]
    att_out = matmul(weights, n)
    residual = add(x, att_out)
    n2 = norm(residual)
    hidden = [[max(0, v) for v in row] for row in matmul(n2, W1)]
    ff = [[v / 4 for v in row] for row in matmul(hidden, transpose(W1))]
    h = add(residual, ff)
    final = norm(h)
    logits = matmul(final, transpose(E))
    probs = [softmax(row) for row in logits]
    return dict(emb=emb, pos=pos, x=x, n=n, scores=scores, masked=masked,
                weights=weights, att_out=att_out, residual=residual,
                n2=n2, ff=ff, h=h, final=final, logits=logits, probs=probs)


def main():
    assert offset([1, 2, 3], [12, 4, 1]) == 23
    assert offset([1, 3, 2], [12, 1, 4]) == 23
    assert matmul([[1, 2, 3], [4, 5, 6]], [[1, 0], [0, 1], [1, -1]]) == [[4, -1], [10, -1]]
    p = softmax([1001, 1002, 1003])
    assert abs(p[-1] - 0.6652409557748218) < 1e-12
    a, b = transformer([0, 1, 2]), transformer([0, 1, 3])
    assert a['logits'][:2] == b['logits'][:2]
    print('CPU numerical checks passed. No benchmark performed.')
    print(json.dumps({'one_token_logits': transformer([0])['logits'],
                      'prefix_logits': a['logits'],
                      'next_id': max(range(4), key=lambda i: a['logits'][-1][i])}, indent=2))


if __name__ == '__main__':
    main()
