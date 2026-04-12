import numpy as np
import matplotlib.pyplot as plt
import Schrodinger as Schrod
import potentiels
import conditionsInitiales as CI

from matplotlib import animation

#/
# PARAMETRES
#/


#Espace
L = 5       # L = longueur totale
dx = 0.009
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 1
dt = 0.0001
T = Schrod.tableauT(Tmax, dt)

#Potentiel
potentiel = potentiels.potentiel_puit_infini(X)

#Condition initiale
psi0 = CI.doubleGauss(X, dx, x0 = -1, sigma = 0.3, k0=10)

#
#CALCUL
#

psi = Schrod.Schrodinger(X, dx, T, dt, psi0, potentiel)


#/
# AFFICHAGE 
#/

#TODO: Extérioriser dans un module, avec des fonctions pour afficher <x>, psi, animer, etc ...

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


n_frames = int(n_t/50)
interval = Tmax/n_frames

fig = plt.figure()
#titre = plt.title([])
line, = plt.plot([],[])
plt.ylim(0,1)
plt.xlim(-L/2, L/2)
#plt.legend()


def animate(i):
    print("animate",i)
    for k in range(0,np.size(T)):
        if T[k] >= i * interval :
            break
    y = np.abs(psi[k])**2
    line.set_data(X,y)
    #titre.set_title('time = %.5d' % t[k])
    return line,


ani = animation.FuncAnimation(fig=fig, func=animate, frames=n_frames, interval=1, blit=True, repeat = False)
ani.save("anim2.gif")