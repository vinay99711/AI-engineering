import numpy as np


def _unbroadcast(g, shape):
    """Sum a gradient down to `shape` (reverse of NumPy broadcasting)."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, s in enumerate(shape):
        if s == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, _prev=(), _op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = tuple(_prev)
        self._op = _op

    shape = property(lambda self: self.data.shape)
    def __repr__(self): return f"Tensor(shape={self.shape}, op='{self._op}')"
    @staticmethod
    def _wrap(x): return x if isinstance(x, Tensor) else Tensor(x)

    # ---------------- element-wise ----------------
    def __add__(self, other):
        other = Tensor._wrap(other); out = Tensor(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += _unbroadcast(out.grad, self.shape); other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = _backward; return out

    def __mul__(self, other):
        other = Tensor._wrap(other); out = Tensor(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.shape); other.grad += _unbroadcast(self.data * out.grad, other.shape)
        out._backward = _backward; return out

    def __pow__(self, k):
        out = Tensor(self.data ** k, (self,), f"**{k}")
        def _backward(): self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward; return out

    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-Tensor._wrap(other))
    def __rsub__(self, other): return Tensor._wrap(other) + (-self)
    def __truediv__(self, other): return self * Tensor._wrap(other) ** -1
    def __rtruediv__(self, other): return Tensor._wrap(other) * self ** -1

    def exp(self):
        out = Tensor(np.exp(self.data), (self,), "exp")
        def _backward(): self.grad += out.data * out.grad
        out._backward = _backward; return out

    def log(self):
        out = Tensor(np.log(self.data), (self,), "log")
        def _backward(): self.grad += out.grad / self.data
        out._backward = _backward; return out

    def tanh(self):
        t = np.tanh(self.data); out = Tensor(t, (self,), "tanh")
        def _backward(): self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward; return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), "relu")
        def _backward(): self.grad += (self.data > 0) * out.grad
        out._backward = _backward; return out

    def gelu(self):                      # tanh approximation used by GPT-2
        x = self.data; c = np.sqrt(2 / np.pi); u = c * (x + 0.044715 * x ** 3); t = np.tanh(u)
        out = Tensor(0.5 * x * (1 + t), (self,), "gelu")
        def _backward():
            du = c * (1 + 3 * 0.044715 * x ** 2)
            self.grad += (0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * du) * out.grad
        out._backward = _backward; return out

    # ---------------- linear algebra & shape ops ----------------
    def __matmul__(self, other):
        other = Tensor._wrap(other); out = Tensor(self.data @ other.data, (self, other), "@")
        def _backward():
            self.grad += _unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.shape)    # dA = dC B^T
            other.grad += _unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.shape)   # dB = A^T dC
        out._backward = _backward; return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")
        def _backward():
            g = out.grad
            if axis is not None and not keepdims: g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)
        out._backward = _backward; return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis, keepdims) * (1.0 / n)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")
        def _backward(): self.grad += out.grad.reshape(self.shape)
        out._backward = _backward; return out

    def transpose(self, *axes):
        out = Tensor(self.data.transpose(*axes), (self,), "T")
        inv = np.argsort(axes)
        def _backward(): self.grad += out.grad.transpose(*inv)
        out._backward = _backward; return out

    def __getitem__(self, idx):                       # embedding lookup / slicing
        out = Tensor(self.data[idx], (self,), "index")
        def _backward(): np.add.at(self.grad, idx, out.grad)          # scatter-ADD: repeated rows accumulate
        out._backward = _backward; return out

    def masked_fill(self, mask, value):
        out = Tensor(np.where(mask, value, self.data), (self,), "mask")
        def _backward(): self.grad += np.where(mask, 0.0, out.grad)
        out._backward = _backward; return out

    # ---------------- backward ----------------
    def backward(self):
        topo, seen, stack = [], set(), [(self, False)]
        while stack:                                   # iterative DFS: no recursion limit on deep graphs
            node, done = stack.pop()
            if done: topo.append(node); continue
            if id(node) in seen: continue
            seen.add(id(node)); stack.append((node, True))
            stack.extend((p, False) for p in node._prev if id(p) not in seen)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo): node._backward()


def softmax(x, axis=-1):
    """softmax with the fused backward  dx = y * (dy - sum(dy*y))"""
    z = x.data - x.data.max(axis=axis, keepdims=True)
    y = np.exp(z); y /= y.sum(axis=axis, keepdims=True)
    out = Tensor(y, (x,), "softmax")
    def _backward(): x.grad += y * (out.grad - (out.grad * y).sum(axis=axis, keepdims=True))
    out._backward = _backward; return out


def cross_entropy(logits, targets):
    """mean NLL over all positions; logits (..., V), targets integer array (...). Fused backward = (softmax - onehot)/N."""
    V = logits.shape[-1]; z = logits.data.reshape(-1, V); t = np.asarray(targets).reshape(-1)
    z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    N = len(t); out = Tensor(-np.log(p[np.arange(N), t] + 1e-300).mean(), (logits,), "xent")
    def _backward():
        d = p.copy(); d[np.arange(N), t] -= 1
        logits.grad += (d / N).reshape(logits.shape) * out.grad
    out._backward = _backward; return out


def layer_norm(x, gamma, beta, eps=1e-5):
    """LayerNorm over the last axis with a fused backward pass."""
    mu = x.data.mean(-1, keepdims=True); var = x.data.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps); xhat = (x.data - mu) * inv
    out = Tensor(xhat * gamma.data + beta.data, (x, gamma, beta), "layernorm")
    def _backward():
        g = out.grad; D = x.shape[-1]; dxhat = g * gamma.data
        x.grad += inv / D * (D * dxhat - dxhat.sum(-1, keepdims=True) - xhat * (dxhat * xhat).sum(-1, keepdims=True))
        gamma.grad += _unbroadcast(g * xhat, gamma.shape); beta.grad += _unbroadcast(g, beta.shape)
    out._backward = _backward; return out
