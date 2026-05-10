import numpy as np
from scipy.linalg import eigh_tridiagonal
import matplotlib.pyplot as plt
import potentiels

def doubleGauss(X, dx, x0, sigma, k0):
    psi_gauche = np.exp(-(X + x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * X)
    psi_droite = np.exp(-(X - x0)**2 / (2 * sigma**2)) * np.exp(-1j * k0 * X)
    psi0 = psi_gauche + psi_droite
    psi0 = psi0.astype(complex)
    
    #normalisation
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)
    
    return psi0

def gauss(X,dx,x0,sigma,k0):
    psi0 = np.exp(-(X - x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * X)
    psi0 = psi0.astype(complex)

    # normalisation
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

    return psi0


#Etat stationnaire et fonctions utiles :
    
# Construction de la matrice tridiagonal du Hamiltonien
def matrice_H(V, dx):
    n_loc = V.size
    d = 1 / dx**2 + V       # d = diagonale principale
    e = (-1 / (2 * dx**2)) * np.ones(n_loc - 1)     # e = sur/sous-diagonale
    return d, e


# diagonalisation (w, v)
def diagonalise(V, dx):
    d, e = matrice_H(V, dx)
    w, v = eigh_tridiagonal(d, e)   # w = valeurs propres (énergies) et v = vecteurs propres
    return d, e, w, v


# Normalisation vecteur
def normalize(m, delta_x):
    m /= np.linalg.norm(m, axis=0)
    m /= np.sqrt(delta_x)
    return m

#fonction à utiliser :
def stationnaire(dx, potentiel, p):
    """
    Renvoie l'état stationnaire n=p du potentiel donné
    """
    d, e, w, v = diagonalise(potentiel, dx)
    psi0 = normalize(v, dx)
    return psi0[:,p]



""" # Pour une superposition de deux états stationnaires :

psi0 = (1/np.sqrt(2)) * v_puit[:, 0] + (1/np.sqrt(2)) * v_puit[:, 1]
psi0 = psi0.astype(complex)

psi0_int = psi0[1:-1].copy()

# Fin superposition
"""