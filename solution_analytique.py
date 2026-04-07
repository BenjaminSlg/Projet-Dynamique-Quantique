import numpy as np

L = 5
n = 100
omega = 1
p_list = [0, 1, 2]

# Grille
dx = L / (n - 1)
x = -L/2 + np.arange(n) * dx
x_int = x[1:-1]     # Points intérieurs seulement, pour imposer psi=0 aux bords


# Puits infini théorique
p = np.arange(n)
psi_theo = np.zeros((len(x), len(p)))
for k in p:
    psi_theo[:, k] = np.sqrt(2 / L) * np.sin((k + 1) * np.pi * (x + L/2) / L)

E_theo = (np.pi * (p + 1) / L)**2 / 2
dens_psi_theo = psi_theo**2