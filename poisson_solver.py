"""
A method for solving the Poisson equation on an arbitrary aperture using a 
sparse matrix representation of the Laplacian operator.
The Laplacian is solved using a sparse linear solver from SciPy.
"""
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


class AperturePoissonSolver:
    """
    Sparse Poisson solver on an arbitrary aperture.
    """

    def __init__(self, aperture_mask):

        self.mask = aperture_mask.astype(bool)

        ny, nx = self.mask.shape

        ids = -np.ones((ny, nx), dtype=int)
        ids[self.mask] = np.arange(np.sum(self.mask))
        self.ids = ids

        N = np.sum(self.mask)

        L = lil_matrix((N, N), dtype=float)

        neighbours = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        ]

        ys, xs = np.nonzero(self.mask)

        for row, (y, x) in enumerate(zip(ys, xs)):

            degree = 0

            for dy, dx in neighbours:

                yy = y + dy
                xx = x + dx

                if yy < 0 or yy >= ny:
                    continue
                if xx < 0 or xx >= nx:
                    continue
                if not self.mask[yy, xx]:
                    continue

                degree += 1
                L[row, ids[yy, xx]] = -1

            L[row, row] = degree

        self.L = csr_matrix(L)

    def solve(self, rhs):
        """
        Solve 
        
            Laplacian(phi) = rhs

        on the aperture.
        """

        b = rhs[self.mask].astype(float)

        b -= np.mean(b)

        x = spsolve(self.L, b)

        phi = np.zeros_like(rhs, dtype=float)
        phi[self.mask] = x

        return phi

    def laplacian(self, values):
        """
        Finite-difference Laplacian on the aperture.
        """

        values = np.asarray(values)

        lap = np.zeros_like(values, dtype=values.dtype)

        ny, nx = values.shape

        for y, x in zip(*np.nonzero(self.mask)):

            centre = values[y, x]

            s = 0
            n = 0

            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:

                yy = y + dy
                xx = x + dx

                if yy < 0 or yy >= ny:
                    continue
                if xx < 0 or xx >= nx:
                    continue
                if not self.mask[yy, xx]:
                    continue

                s += values[yy, xx]
                n += 1

            lap[y, x] = s - n * centre

        return lap