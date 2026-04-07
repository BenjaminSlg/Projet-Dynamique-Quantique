import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

#/
# OUTILS NUMERIQUE
#/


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


def reconstruit_avec_bords_nuls(v_int):
    n_int, n_etats = v_int.shape
    v_complet = np.zeros((n_int + 2, n_etats))
    v_complet[1:-1, :] = v_int
    return v_complet
