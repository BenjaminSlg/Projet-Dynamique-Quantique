import numpy as np
import matplotlib.pyplot as plt
import Schrodinger as Schrod
import potentiels
import conditionsInitiales as CI

#/
# PARAMETRES
#/


#Espace
L = 5       # L = longueur totale
dx = 0.05
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 1
dt = 0.0001

#Potentiel
potentiel = potentiels.potentiel_puit_infini(X)

#Condition initiale
psi0 = CI.doubleGauss(X, dx, x0 = -1, sigma = 0.3, k0=10)

#
#CALCUL
#

psi = Schrod.Schrodinger(X, dx, Tmax, dt, psi0, potentiel)


#/
# AFFICHAGE 
#/


# Densité à différents instants
plt.figure()
n_t = int(Tmax/dt)
for k in [0, n_t//10, n_t // 4, n_t // 2, n_t-1]:
    plt.plot(X, np.abs(psi[k])**2, label=rf"$t={dt*k:.3f}$")

plt.xlabel("x")
plt.ylabel(r"$|\psi(x,t)|^2$")
plt.title("Puit infini : évolution temporelle avec RK4")
plt.legend()
plt.tight_layout()
