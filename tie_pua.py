import numpy as np
from poisson_solver import AperturePoissonSolver


class TIEPUA:
    """
    Transport of Intensity Equation Phase Unwrapping Algorithm
    (TIE-PUA) for arbitrary apertures.

    Parameters
     - mask : ndarray of bool
         - Mask representing the shape of the aperture.

    Notes:
        The Poisson solver is constructed once and reused for all
        subsequent unwrap operations.
    """

    def __init__(self, mask):
        self.mask = mask.astype(bool)
        self.solver = AperturePoissonSolver(self.mask)

    @staticmethod
    def wrap(phi):
        """
        Wrap phase into [-pi, pi].
        """
        return np.angle(np.exp(1j * phi))

    def unwrap(self, phi_wrapped):
        """
        Single-step TIE-PUA.

        Parameters
         - phi_wrapped : ndarray
             - Wrapped phase in [-pi, pi].

        Returns
         - phi : ndarray
             - Unwrapped phase.
        """

        P = np.exp(1j * phi_wrapped)

        lap_P = self.solver.laplacian(P)

        rhs = np.imag(
            np.exp(-1j * phi_wrapped) * lap_P
        )

        phi = self.solver.solve(-rhs)

        return phi

    def iterative_unwrap(
        self,
        phi_wrapped,
        epsilon=1e-8,
        max_iter=50,
        verbose=True,
        return_history=True,
    ):
        """
        Iterative TIE-PUA.

        Parameters
         - phi_wrapped : ndarray
             - Wrapped phase.

         - epsilon : float
             - RMS convergence criterion.

         - max_iter : int
             - Maximum number of iterations.

         - verbose : bool
             - Print RMS correction each iteration.

         - return_history : bool
             - Return RMS history.

        Returns
         - phi_uw : ndarray
             - Unwrapped phase.

         - rms_history : ndarray, optional
             - RMS correction history.
        """

        phi_uw = self.unwrap(phi_wrapped)

        rms_history = []

        for k in range(max_iter):

            phi_i = self.wrap(phi_uw)

            delta_phi_i = self.wrap(
                phi_wrapped - phi_i
            )

            delta_phi_c = self.unwrap(
                delta_phi_i
            )

            rms = np.sqrt(
                np.mean(delta_phi_c[self.mask] ** 2)
            )

            rms_history.append(rms)

            if verbose:
                print(
                    f"iter {k+1:2d}: "
                    f"RMS correction = {rms:.3e}"
                )

            phi_uw += delta_phi_c

            if rms < epsilon:
                break

        rms_history = np.asarray(rms_history)

        if return_history:
            return phi_uw, rms_history

        return phi_uw