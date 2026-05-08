import numpy as np

def potentiel_puit_infini(x):
    x = np.asarray(x)
    return np.zeros_like(x)


def potentiel_harmonique(x, omega):
    x = np.asarray(x)
    return 0.5 * x**2 * omega**2

def murTriangle(x, x0, largeur, hauteur):
    x=np.asarray(x)
    m = hauteur-(2*hauteur/largeur)*np.abs(x - x0)
    return np.maximum(m, 0)

#TODO : potentiel gaussien    
#def gauss(X,dx,x0,sigma,k0):
#    pot = np.exp(-(X - x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * X)
#    psi0 = psi0.astype(complex)

    # normalisation
#    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

#    return psi0

def double_puit (x, A, g):
    x = np.asarray(x)
    return A*((x/g)**2 - 1)**2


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