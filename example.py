import numpy as np
import matplotlib.pyplot as plt
from tie_pua import TIEPUA
from aperture import chamfered_square_pupil, gaussian_phase

# define aperture
pupil_size = 512
pupil, mask = chamfered_square_pupil(pupil_size, fill=0.9)



# define phase on the aperture
pitch = ((pupil_size) / 12)*.9
amp_waves = 4 * np.pi
amp = 2 * np.pi * amp_waves
phase = gaussian_phase(pupil_size, center=(108, 148), actuator_pitch=pitch, amp=amp)
print(np.max(np.gradient(phase)))


phase_wrapped = np.angle(np.exp(1j * phase)) # wrap the phase to [-pi, pi]

unwrapper = TIEPUA(mask) # define the unwrapping object inside the aperture mask
phase_unwrapped, rms = TIEPUA.iterative_unwrap( # unwrap phase
        unwrapper,
        phi_wrapped=phase_wrapped,
        max_iter=100
    )


# plot the results

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
im1 = ax[0].imshow(phase_wrapped, cmap='RdBu_r')
ax[0].set_title('Wrapped Phase')
im2 = ax[1].imshow(phase_unwrapped, cmap='RdBu_r')
ax[1].set_title('Unwrapped Phase')
fig.colorbar(im1, ax=ax[0], label='Radians')
fig.colorbar(im2, ax=ax[1], label='Radians')

plt.figure(figsize=(6, 5))
plt.plot(np.arange(len(rms)), rms)
plt.xlabel('Iteration')
plt.ylabel('RMS Error')
plt.yscale('log')
plt.title('Self-Convergence')

# piston is subtracted from difference, defined here as the value at the center of the pupil where there was no phase from the Guassian
diff = (phase - phase_unwrapped) - (phase - phase_unwrapped)[pupil_size//2, pupil_size//2]
diff[~mask] = np.nan

plt.figure(figsize=(6, 5))
plt.imshow(diff, cmap='RdBu_r')
plt.colorbar(label='Radians')
plt.title('Reconstructed Phase Error')
plt.show()
