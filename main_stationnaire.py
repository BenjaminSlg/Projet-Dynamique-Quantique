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
L = 5     # L = longueur totale
dx = 0.01
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 10
dt = 0.0001
T = Schrod.tableauT(Tmax, dt)


#Potentiel

potentiel = potentiels.potentiel_harmonique(X, omega = 1)

#Condition initiale

p = [0,2,5] #liste des n énergies étudiées
psi0 = list()

for i in range(0,len(p)):
    psi0.append(CI.stationnaire(dx, potentiel, p[i]))

#
#CALCUL
#

psi = list()
for i in range(0,len(p)):
    psi.append(Schrod.Schrodinger(X, dx, T, dt, psi0[i], potentiel))


#/
# AFFICHAGE 
#/


#
fig, ax = plt.subplots()
ax.set_xlabel('X')
ax.set_ylabel(r"$|\psi(x,t)|^2$")


for i in range(0,len(p)):
    ax.plot(X, np.abs(psi[i][0])**2, label="$\psi_{p}(t=0)$".format(p=p[i]), linestyle = "dotted", color = plt.rcParams['axes.prop_cycle'].by_key()['color'][i])
    ax.plot(X, np.abs(psi[i][-1])**2, label="$\psi_{p}(t=Tmax)$".format(p=p[i]), color = plt.rcParams['axes.prop_cycle'].by_key()['color'][i])

fig.legend()

ax.set_title("Etats stationnaires dans un potentiel harmonique (Tmax = {Tmax}".format(Tmax = Tmax))
plt.show()





# Evolution de la norme et de la moyenne des opérateurs :

def moyenne_x(psi, x, dx):      # ⟨x⟩
    return np.real(np.sum(x * np.abs(psi)**2, axis = 1) * dx)


def calcul_p(psi, dx):      # p
    p_moy = np.zeros_like(psi, dtype=complex)
    p_moy[:][1:-1] = -1j * (psi[:][2:] - psi[:][:-2]) / (2 * dx)
    return p_moy


def moyenne_p(psi, dx):     # ⟨p⟩
    p_moy = calcul_p(psi, dx)
    return np.real(np.sum(np.conj(psi) * p_moy, axis = 1) * dx)


def moyenne_H(psi_int, V, dx):      # ⟨H⟩
    Hpsi = Schrod.calcul_Hpsi(psi_int.transpose(), V, dx)
    Hpsi = Hpsi.transpose()
    return np.real(np.sum(np.conj(psi_int) * Hpsi, axis = 1) * dx)


fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 8))

for i in range(0,len(p)):
    #Norme |psi_n|^2 - |psi_n(t=0)|^2
    axs[0].plot(T, dx*(np.sum(np.abs(psi[i])**2 - np.abs(psi[i][0])**2 , axis = 1)), color = plt.rcParams['axes.prop_cycle'].by_key()['color'][i], linewidth = 2)
    #<x>
    axs[1].plot(T, moyenne_x(psi[i], X, dx), color = plt.rcParams['axes.prop_cycle'].by_key()['color'][i], linewidth = 2)
    #<p>
    axs[2].plot(T, moyenne_p(psi[i], dx), color = plt.rcParams['axes.prop_cycle'].by_key()['color'][i], linewidth = 2)


axs[0].set_ylabel(r"Variation de $\int |\psi(x,t)|^2 dx$")
axs[0].set_title("Évolution de la norme et des valeurs moyennes <x> et <p>")


axs[1].set_ylabel(r"$\langle x \rangle$")
axs[1].grid(alpha=0.3)



axs[2].set_ylabel(r"$\langle p \rangle$")
axs[2].grid(alpha=0.3)

axs[2].set_xlabel(r"$t$")


plt.tight_layout()
plt.show()


"""
# Moyenne des opérateurs
plt.figure()
plt.plot(t, x_moy_t)
plt.xlabel("t")
plt.ylabel(r"$\langle x \rangle$")
plt.title(r"Valeur moyenne de la position")
plt.tight_layout()

plt.figure()
plt.plot(t, p_moy_t)
plt.xlabel("t")
plt.ylabel(r"$\langle p \rangle$")
plt.title(r"Valeur moyenne de l'impulsion")
plt.tight_layout()

plt.figure()
plt.plot(t, H_moy_t)
plt.xlabel("t")
plt.ylabel(r"$\langle H \rangle$")
plt.title(r"Valeur moyenne du Hamiltonien")
plt.tight_layout()
"""


#affichage.afficherDecoupageT(X, psi, potentiel, Tmax, dt, decoupageT=[0.33,0.66], titre = "double puit")


#affichage.animer(X, L, potentiel, psi, T, Tmax, n_frames=int(np.shape(T)[0]/500), titre = "test")