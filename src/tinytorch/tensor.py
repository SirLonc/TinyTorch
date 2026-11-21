"""Tensor storage, shape operations and differentiable arithmetic (stages 2–3)."""
import numpy as np

class Tensor:
    def __init__(self, data: object, *, requires_grad: bool = False) -> None:
        self.data = np.asarray(data)
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            raise TypeError(f"requires_grad=True requires a floating-point dtype, got {self.data.dtype}")
        self.requires_grad = requires_grad
        self.grad = None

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

    def __add__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other_data = other
        else:
            return NotImplemented

        data = self.data + other_data

        return Tensor(data)

    def __radd__(self, other):
        return self + other 

    def __mul__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other_data = other
        else:
            return NotImplemented

        data = self.data * other_data

        return Tensor(data)

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other_data = other
        else:
            return NotImplemented

        data = self.data - other_data

        return Tensor(data)

    def __rsub__(self, other):
        return (-1 * self) + other

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other_data = other
        else:
            return NotImplemented

        data = self.data / other_data

        return Tensor(data)

    def __rtruediv__(self, other):
        if isinstance(other, Tensor):
            other_data = other.data
        elif isinstance(other, (int, float)):
            other_data = other
        else:
            return NotImplemented

        data = other_data / self.data

        return Tensor(data)

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            return NotImplemented
        elif np.issubdtype(self.dtype, np.integer) and exponent < 0:
            data = self.data.astype(np.float64)
            data = np.pow(data, exponent)
        else:
            data = np.pow(self.data, exponent)
        return Tensor(data)

    def sum(self, axis=None, keepdims=False):
        data = np.sum(self.data, axis=axis, keepdims=keepdims)
        return Tensor(data)

    def mean(self, axis=None, keepdims=False):
        data = np.mean(self.data, axis=axis, keepdims=keepdims)
        return Tensor(data)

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

        

