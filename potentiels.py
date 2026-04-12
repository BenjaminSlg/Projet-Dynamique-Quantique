import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

def potentiel_puit_infini(x):
    x = np.asarray(x)
    return np.zeros_like(x)


def potentiel_harmonique(x, omega):
    x = np.asarray(x)
    return 0.5 * x**2 * omega**2

"""def potentiel_puit_l(X,longueur):
    #crée un puit infini d'une longueur plus petite que le domaine étudié
    V = np.full(np.size(X),np.inf) # !!!! np.inf ne fonctionne pas avec la diagonalisation
    start = 0
    stop = 0
    for i in range(0,np.size(X)):
        if X[i] <= -longueur/2:
            start = i
        elif X[i] <= longueur/2:
            stop = i
    V[start:stop] = 0
    return V"""