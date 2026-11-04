"""Regression tests for the non-square SVD factor contract used by LoRA-GA."""

import unittest

from cuda32_loraga_compat import svd_lowrank_torch_contract


class _ShapeOnlyTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def __getitem__(self, index):
        if not isinstance(index, tuple):
            index = (index,)
        shape = []
        for axis, extent in enumerate(self.shape):
            selector = index[axis] if axis < len(index) else slice(None)
            if isinstance(selector, slice):
                start, stop, step = selector.indices(extent)
                shape.append(len(range(start, stop, step)))
            elif selector is not Ellipsis:
                continue
            else:
                shape.extend(self.shape[axis:])
                break
        return _ShapeOnlyTensor(shape)

    def transpose(self, axis_a, axis_b):
        shape = list(self.shape)
        shape[axis_a], shape[axis_b] = shape[axis_b], shape[axis_a]
        return _ShapeOnlyTensor(shape)


class _NumpyTorchFacade:
    class linalg:
        @staticmethod
        def svd(matrix, full_matrices=False):
            rows, columns = matrix.shape
            rank = min(rows, columns)
            return (_ShapeOnlyTensor((rows, rank)), _ShapeOnlyTensor((rank,)),
                    _ShapeOnlyTensor((rank, columns)))


class SvdLowrankContractTest(unittest.TestCase):
    def test_non_square_gradient_returns_right_vectors_as_columns(self):
        gradient = _ShapeOnlyTensor((128, 896))
        u, singular_values, v = svd_lowrank_torch_contract(
            gradient, q=16, torch_module=_NumpyTorchFacade
        )

        self.assertEqual(u.shape, (128, 16))
        self.assertEqual(singular_values.shape, (16,))
        self.assertEqual(v.shape, (896, 16))


if __name__ == "__main__":
    unittest.main()
