import numpy as np
import matplotlib.pyplot as plt
import Schrodinger as Schrod
import potentiels
import conditionsInitiales as CI

from matplotlib import animation


def afficherDecoupageT(X, psi, potentiel, Tmax, dt, titre = "", decoupageT = [0.1, 0.25, 0.5]):
    """

    Parameters
    ----------
    X : le tableau X
    
    psi : le psi caculé à afficher
    
    potentiel : le potentiel
    
    Tmax : le temps max
    
    dt : le pas de temps
    
    titre : le titre du graphique
    
    decoupageT : un tableau de float entre ]0;1[ qui correspond au découpage dans Tmax à effectuer

    RETURNS : 
    Affiche un graphe de psi au cours du temps selon le découpage donné par dessus le potentiel
    """
    
    fig, ax1 = plt.subplots()
    ax1.set_xlabel('X')
    ax1.set_ylabel(r"$|\psi(x,t)|^2$")


    n_t = int(Tmax/dt)
    
    ax1.plot(X, np.abs(psi[0])**2, label=rf"$t={dt*0:.3f}$")
    
    for k in decoupageT:
        ax1.plot(X, np.abs(psi[int(k*Tmax/dt)])**2, label=rf"$t={Tmax*k:.3f}$")
        
    ax1.plot(X, np.abs(psi[n_t - 1])**2, label=rf"$t={dt*(n_t - 1):.3f}$")
    
        

    ax2 = ax1.twinx()   
    ax2.plot(X, potentiel, label = 'potentiel')
    ax2.set_ylabel("potentiel")

    fig.legend()
    fig.tight_layout()

    ax1.set_title(titre)
    plt.show()
    
def animer(X, L, potentiel, psi, T, Tmax, n_frames, titre = "anim"):

    interval = Tmax/n_frames

    y = np.abs(psi)**2

    fig, ax1 = plt.subplots()
    ax1.set_xlabel('X')
    ax1.set_ylabel(r"$|\psi(x,t)|^2$")
    ax1.set_ylim(0, np.max(y))
    line, = ax1.plot([],[])


    def animate(i):
        #print("animate",i)
        for k in range(0,np.size(T)):
            if T[k] >= i * interval :
                break
        line.set_data(X,y[k])
        #titre.set_title('time = %.5d' % t[k])
        return line,

    ax2 = ax1.twinx()   
    ax2.plot(X, potentiel, label = 'potentiel', color = 'r')
    ax2.set_ylabel("potentiel")

    fig.legend()
    #fig.tight_layout()

    ani = animation.FuncAnimation(fig=fig, func=animate, frames=n_frames, interval=1, blit=True, repeat = False)
    ani.save(titre + ".gif")
    print("animation terminée :", titre+'.gif')