"""Tensor storage, shape operations and differentiable arithmetic (stages 2–3)."""
import numpy as np
from collections.abc import Callable, Iterable
from math import prod

class Tensor:
    def __init__(self, data: object, *, children: Iterable[Tensor] = (), requires_grad: bool = False) -> None:
        self.data = np.asarray(data)
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            raise TypeError(f"requires_grad=True requires a floating-point dtype, got {self.data.dtype}")
        self.requires_grad = requires_grad
        self.grad = None
        self.prev = set(children)
        if requires_grad:
            self.grad = np.zeros_like(self.data)
            self._backward: Callable[[], None] = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    def __repr__(self):
        return (f"data={self.data}, requires_grad={self.requires_grad}, grad={self.grad}, shape={self.shape}, dtype={self.dtype}")

    def item(self):
        if self.size != 1:
            raise ValueError(".item() requires Tensor.size=1")
        return self.data.item()
    @staticmethod
    def sum_to_size(arr:np.ndarray, target_shape:tuple)->np.ndarray:
        arr = np.asanyarray(arr)

        if arr.shape == target_shape:
            return arr 
        ndim_diff = arr.ndim - len(target_shape)
        axes_to_sum = list(range(ndim_diff))

        for i, (dim, target_dim) in enumerate(zip(arr.shape[ndim_diff:], target_shape)):
            if target_dim == 1 and dim != 1:
                axes_to_sum.append(i + ndim_diff)
        res = arr.sum(axis=tuple(axes_to_sum), keepdims=True)
        return res.reshape(target_shape)

    def __add__(self, other):

        children = ()
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other = Tensor(other)
            other_data = other.data
        else:
            return NotImplemented

        if self.requires_grad or other.requires_grad:
            children = (self, other)
        data = self.data + other_data
        out = Tensor(data, children=children,requires_grad=(self.requires_grad or other.requires_grad))

        def backward() -> None:
            if self.requires_grad:
                self.grad += self.sum_to_size(out.grad, self.grad.shape)
            if other.requires_grad:
                other.grad += self.sum_to_size(out.grad, other.grad.shape)

        out._backward = backward
        return out

    def __radd__(self, other):
        return self + other 

    def __mul__(self, other):
        children = ()
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other = Tensor(other)
            other_data = other.data
        else:
            return NotImplemented

        if self.requires_grad or other.requires_grad:
            children = (self, other)
        data = self.data * other_data
        out = Tensor(data, children=children,requires_grad=(self.requires_grad or other.requires_grad))

        def backward() -> None:
            if self.requires_grad:
                self.grad += self.sum_to_size(out.grad * other.data, self.grad.shape)
            if other.requires_grad:
                other.grad += self.sum_to_size(out.grad * self.data, other.grad.shape)

        out._backward = backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other = Tensor(other)
        else:
            return NotImplemented

        return self + (-other)

    def __rsub__(self, other):
        return (-1 * self) + other

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other = Tensor(other)
        else:
            return NotImplemented

        return self * (other**-1)

    def __rtruediv__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other = Tensor(other)
        else:
            return NotImplemented

        return (self**-1) * (other)

    def __pow__(self, exponent):
        children = ()
        if not isinstance(exponent, (int, float)):
            return NotImplemented
        elif np.issubdtype(self.dtype, np.integer) and exponent < 0:
            data = self.data.astype(np.float64)
            data = np.pow(data, exponent)
        else:
            data = np.pow(self.data, exponent)

        if self.requires_grad:
            children = (self,)

        out = Tensor(data,children=children,requires_grad=self.requires_grad)

        def backward() -> None:
            if self.requires_grad:
                if exponent != 0:
                    self.grad += (exponent * self.data ** (exponent-1) * out.grad)

        out._backward = backward
        return out

    def sum(self, axis=None, keepdims=False):
        data = np.sum(self.data, axis=axis, keepdims=keepdims)
        children = (self,) if self.requires_grad else ()
        out = Tensor(data, children=children, requires_grad=self.requires_grad)

        def backward() -> None:
            if self.requires_grad:
                grad = out.grad
                # NumPy also accepts axis=0 or -1 for scalar sums.
                if axis is not None and not keepdims and self.ndim > 0:
                    grad = np.expand_dims(grad, axis=axis)
                self.grad += np.broadcast_to(grad, self.shape)

        out._backward = backward
        return out

    def mean(self, axis=None, keepdims=False):
        data = np.mean(self.data, axis=axis, keepdims=keepdims)
        children = (self,) if self.requires_grad else ()
        out = Tensor(data, children=children, requires_grad=self.requires_grad)

        def backward() -> None:
            if self.requires_grad:
                axes = axis if isinstance(axis, tuple) else (axis,)
                count = self.size if axis is None else prod(self.shape[dim] for dim in axes)
                if count == 0:
                    return

                grad = out.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis=axis)
                self.grad += np.broadcast_to(grad, self.shape) / count

        out._backward = backward
        return out

    def reshape(self, shape:tuple):
        data = self.data
        data = data.reshape(shape)
        return Tensor(data)

    def transpose(self, dim0:int, dim1:int):
        data = self.data
        data = np.swapaxes(data, dim0, dim1)
        return Tensor(data)

    def permute(self, dims:tuple):
        data = self.data 
        data = np.transpose(data, dims)
        return Tensor(data)

    def __getitem__(self, key):
        return Tensor(self.data[key])

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)

        data = np.matmul(self.data, other.data)
        return Tensor(data)

    def backward(self, gradient=None) -> None:
            """Propagate gradients through the graph ending at this value.
            """
            stack = []
            visited = set()
            if not self.requires_grad:
                raise TypeError("Can't apply backward because requires_grad=False")
            
            if gradient is None:
                if self.size != 1:
                    raise TypeError("If gradient is None self.size must be equal 1")
                grad = np.ones_like(self.data)
            else:
                grad = np.asanyarray(gradient)
                if grad.shape != self.shape:
                    raise TypeError("gradient.shape and self.shape missmatch")
            if not self.prev:
                self.grad += grad
            else:
                self.grad = grad

            
            def dfs(v):
                if v not in visited and v.requires_grad:
                    visited.add(v)
                    for child in v.prev:
                        dfs(child)
                    stack.append(v)
            dfs(self)
    
            for node in reversed(stack):
                if node.requires_grad:
                    node._backward()
    
            for node in reversed(stack):
                if node.prev:
                    node.grad = np.zeros_like(node.grad)


        
        



