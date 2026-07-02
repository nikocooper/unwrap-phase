"""
Holds functions for generating various pupil functions and 
phase maps for use in testing phase unwrapping algorithms.
"""

import numpy as np

def circular_pupil(size):
    """
    Generate a circular pupil. Pupil is centered on the pixel (size/2, size/2) for a even-sized array,
    and (size/2, size/2) rounded up for an odd-sized array.

    Parameters:
     - size: int
        Size of the output array (size x size).
    Returns:
        - pupil: complex ndarray
            Complex valued circular pupil.
        - mask: bool ndarray
            Mask indicating the location of the pupil.
    """
    x = np.arange(-size//2, size//2)
    y = np.arange(-size//2, size//2)

    X, Y = np.meshgrid(x, y)

    radius = size // 2

    pupil = np.zeros((size, size), dtype=np.complex128)
    pupil[X**2 + Y**2 <= radius**2] = 1
    mask = pupil.astype(bool)
    return pupil, mask

def chamfered_square_pupil(size, fill=0.9, corner_frac=0.1):
    """
    Generate a square pupil with square corner cut-outs. Replicates a DM surface with chamfered corners.

    Parameters
     - size : int
        - Output image size.

     - fill : float
        - Fraction of the array occupied by the aperture.
            1.0 fills the array, 0.9 leaves a border.

     - corner_frac : float
         - Size of each square corner cut as a fraction of the aperture width.

    Returns
     - pupil : complex ndarray
         - Complex valued square aperture.

     - mask : bool ndarray
         - mask the size of the aperture.
    """

    pupil = np.zeros((size, size), dtype=np.complex128)
    mask = np.zeros((size, size), dtype=bool)

    width = int(round(fill * size))

    x0 = (size - width) // 2
    x1 = x0 + width

    mask[x0:x1, x0:x1] = True

    cut = int(round(corner_frac * width))

    mask[x0:x0+cut, x0:x0+cut] = False          
    mask[x0:x0+cut, x1-cut:x1] = False       
    mask[x1-cut:x1, x0:x0+cut] = False  
    mask[x1-cut:x1, x1-cut:x1] = False

    pupil[mask] = 1.0

    return pupil, mask

def gaussian_phase(
    size,
    center = (128, 128),
    actuator_pitch=1,
    amp=1,
):
    """
    Generate a phase map consisting of a single Gaussian function, modeling a DM actuator.

    Parameters
     - size : int
         - Output image size (size x size).

     - center : tuple of float
         - (x, y) coordinates of the actuator center in pixels.

     - actuator_pitch : float
         - Actuator pitch in pixels.

     - amp : float
         - Peak phase amplitude in radians.

    Returns
     - phase : ndarray
         - Phase map in radians.
    """

    x0, y0 = center

    x = np.arange(size)
    y = np.arange(size)
    X, Y = np.meshgrid(x, y)

    sigma = actuator_pitch / np.sqrt(-2*np.log(0.13)) # 13% actuator coupling

    phase = amp * np.exp(
        -((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2)
    )

    return phase