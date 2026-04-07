import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

#/
# POTENTIELS
#/
omega = 1

def potentiel_puit_infini(x):
    x = np.asarray(x)
    return np.zeros_like(x)


def potentiel_harmonique(x):
    x = np.asarray(x)
    return 0.5 * x**2 * omega**2