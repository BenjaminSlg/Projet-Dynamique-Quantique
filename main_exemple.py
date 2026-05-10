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
L = 10      # L = longueur totale
dx = 0.01
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 5
dt = 0.0001
T = Schrod.tableauT(Tmax, dt)

#Potentiel
potentiel = potentiels.double_puit(X, A = 4, g = 3)

#Condition initiale
psi0 = CI.gauss(X, dx, x0 = -3, sigma = 1, k0=2)

#
#CALCUL DE PSI
#

psi = Schrod.Schrodinger(X, dx, T, dt, psi0, potentiel)


#/
# AFFICHAGE 
#/


affichage.animer(X, L, potentiel, psi, T, Tmax, n_frames=int(np.shape(T)[0]/500), titre = "exemple_gauss_2puit")