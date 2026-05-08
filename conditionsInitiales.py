import numpy as np

# Normalisation vecteur
def normalize(m, delta_x):
    m /= np.linalg.norm(m, axis=0)
    m /= np.sqrt(delta_x)
    return m

def doubleGauss(X, dx, x0, sigma, k0):
    psi_gauche = np.exp(-(X + x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * X)
    psi_droite = np.exp(-(X - x0)**2 / (2 * sigma**2)) * np.exp(-1j * k0 * X)
    psi0 = psi_gauche + psi_droite
    psi0 = psi0.astype(complex)
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)
    
    return psi0

def gauss(X,dx,x0,sigma,k0):
    psi0 = np.exp(-(X - x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * X)
    psi0 = psi0.astype(complex)

    # normalisation
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

    return psi0


#TODO : état stationnaire :
#def stationnaire(X,)


""" # Pour un état stationnaire :

psi0 = v_puit[:, 0].astype(complex)     # choix de l'état initial avant évolution tempsorelle (p=0 : état fondamental)

psi0_int = psi0[1:-1].copy()        # on retire les bords du vecteur propre

# Fin état stationnaire
"""


""" # Pour une superposition de deux états stationnaires :

psi0 = (1/np.sqrt(2)) * v_puit[:, 0] + (1/np.sqrt(2)) * v_puit[:, 1]
psi0 = psi0.astype(complex)

psi0_int = psi0[1:-1].copy()

# Fin superposition
"""


"""# Pour un paquet d'onde Gaussien :

psi0 = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * x)
psi0[0] = 0
psi0[-1] = 0
psi0 = psi0.astype(complex)

# normalisation
psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

# points intérieurs
psi0_int = psi0[1:-1].copy()

# Largeur analytique du paquet d'onde
delta_x0 = sigma / np.sqrt(2)
largeur_analytique = delta_x0 * np.sqrt(1 + t**2 / (4 * delta_x0**4))

# Fin paquet d'onde
"""