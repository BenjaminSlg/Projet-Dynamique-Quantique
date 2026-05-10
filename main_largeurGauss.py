import numpy as np
import matplotlib.pyplot as plt
import Schrodinger as Schrod
import potentiels
import conditionsInitiales as CI
import affichage

from matplotlib import animation

#/
# PARAMETRES
#/


#Espace
L = 20     # L = longueur totale
dx = 0.01
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 5
dt = 0.0001
T = Schrod.tableauT(Tmax, dt)


#Potentiel

potentiel = potentiels.potentiel_puit_infini(X)

#Condition initiale

sigma = 1
x0 = 0
k0 = 0
psi0 = CI.gauss(X, dx, x0 = x0, sigma = sigma, k0 = k0)

#
#CALCUL
#


psi = Schrod.Schrodinger(X, dx, T, dt, psi0, potentiel)


#/
# AFFICHAGE 
#/


def moyenne_x(psi, x, dx):      # ⟨x⟩
    return np.real(np.sum(x * np.abs(psi)**2, axis = 1) * dx)

def moyenne_x2(psi, x, dx):     # ⟨x^2⟩
    return np.real(np.sum((x**2) * np.abs(psi)**2, axis = 1) * dx)

delta_x0 = sigma / np.sqrt(2)
largeur_theo = delta_x0 * np.sqrt(1 + T**2 / (4 * delta_x0**4))

largeur = np.sqrt(moyenne_x2(psi, X, dx) - (moyenne_x(psi, X, dx))**2)

plt.plot(T, largeur, label = 'largeur simulée')
plt.plot(T, largeur_theo, linestyle = ":", label = 'largeur théorique')
plt.legend()
plt.title("Evolution de la largeur du paquet d'onde gaussien")
plt.xlabel("Temps")
plt.show()

affichage.afficherDecoupageT(X, psi, potentiel, Tmax, dt, decoupageT=[0.33,0.66], titre = "Evolution d'un paquet d'onde gaussien")
affichage.animer(X, L, potentiel, psi, T, Tmax, n_frames=int(np.shape(T)[0]/500), titre = "paquetGauss")

#affichage.afficherDecoupageT(X, psi, potentiel, Tmax, dt, decoupageT=[0.33,0.66], titre = "double puit")


#affichage.animer(X, L, potentiel, psi, T, Tmax, n_frames=int(np.shape(T)[0]/500), titre = "test")