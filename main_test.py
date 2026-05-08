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
L = 10      # L = longueur totale
dx = 0.01
X = Schrod.tableauX(L, dx)

#Temps
Tmax = 5
dt = 0.0001
T = Schrod.tableauT(Tmax, dt)

#Potentiel
potentiel = potentiels.double_puit(X, A = 10, g = 3)

#Condition initiale
psi0 = CI.gauss(X, dx, x0 = -2, sigma = 1, k0=2)

#
#CALCUL
#

psi = Schrod.Schrodinger(X, dx, T, dt, psi0, potentiel)


#/
# AFFICHAGE 
#/

#TODO: Extérioriser dans un module, avec des fonctions pour afficher <x>, psi, animer, etc ...

# Densité à différents instants

fig, ax1 = plt.subplots()
ax1.set_xlabel('X')
ax1.set_ylabel(r"$|\psi(x,t)|^2$")
n_t = int(Tmax/dt)
for k in [1, n_t//10, n_t // 4, n_t // 2, n_t-1]:
    ax1.plot(X, np.abs(psi[k])**2, label=rf"$t={dt*k:.3f}$")
    
ax2 = ax1.twinx()   
ax2.plot(X, potentiel, label = 'potentiel')
ax2.set_ylabel("potentiel")

fig.legend()
fig.tight_layout()

ax1.set_title("Puit infini : évolution temporelle avec RK4")
plt.show()

"""
n_frames = int(n_t/50)
interval = Tmax/n_frames

fig = plt.figure()
#titre = plt.title([])
plt.plot(X,potentiel)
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
"""