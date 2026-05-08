import numpy as np
from rk4 import rk4


def calcul_Hpsi(psi, V, dx):
    #Calcule l'hamiltonien fois le vecteur psi en utilisant la méthode des différences finies
    Hpsi = np.zeros(len(psi), dtype=np.clongdouble)

    Hpsi[1:-1] = (
        -(1 / (2 * dx**2)) * (psi[2:] - 2 * psi[1:-1] + psi[:-2])
        + V[1:-1] * psi[1:-1]
    )

    Hpsi[0] = (
        -(1 / (2 * dx**2)) * (psi[1] - 2 * psi[0])
        + V[0] * psi[0]
    )

    Hpsi[-1] = (
        -(1 / (2 * dx**2)) * (-2 * psi[-1] + psi[-2])
        + V[-1] * psi[-1]
    )

    return Hpsi



def deriv_schrodinger(t, psi_t, params):
    #d psi/dt = -i H psi
    V = params["V"]
    dx = params["dx"]
    return -1j * calcul_Hpsi(psi_t, V, dx) #dpsi/dt = -i H psi



def Schrodinger(X, dx, T, dt, psi0, potentiel):

    """
    Renvoie un tableau bi-dimensionnel psi(x,t) qui est le résultat de l'équation de schrodinger selon :
        X : le domaine spatial étudié. Doit être un tableau de positions espacées constamment d'un pas dx, créé avec la fonction tableauX
        dx : le pas de précision à utiliser dans l'espace (float)
        T : le domaine temporel étudié. Doit être un tableau de temps espacées constamment d'un pas dt, créé avec la fonction tableauT
        dt : le pas de précision temporel (float)
        psi0 : les conditions initiales psi(x,t=t0) sous forme d'un tableau sur x (numpy array)
        potentiel : le potentiel constant à étudier sous forme d'un tableau sur x (numpy array)
    """


#Création d'un tableau étendu pour fixer les bornes à 0 :
    psi_etendu = np.zeros((np.size(T), np.size(X) + 2), dtype= np.clongdouble) #L'indice 0 et -1 sont en dehors du domaine étudié
    psi_etendu[0][1:1+len(psi0)] = psi0 #conditions initiales à t=0
    
#Paramètres utiles pour rk4 et deriv schrodinger:
    V = np.zeros(np.size(X)+2)
    V[1:-1] = potentiel
    params = {"V": V, "dx": dx}

#Calcul de psi avec rk4
    for k in range(np.size(T)-1):
        psi_etendu[k+1] = rk4(T[k], dt, psi_etendu[k], deriv_schrodinger, params)
        psi_etendu[k+1, 0] = 0
        psi_etendu[k+1, -1] = 0


    return psi_etendu[:,1:-1] #On slice les valeurs hors domaine pour ne renvoyer que un psi dans le domaine




def tableauX(L,dx):
    #Renvoi un tableau de positions centrées sur 0, d'un pas dx, et d'une longueur maximale L
    n_x = np.floor(L/dx).astype(int) #floor pour ne pas dépasser L
    return np.linspace(-n_x*dx/2, n_x*dx/2, n_x) #stop start permet de centrer tout en s'assurant que l'espace est découpé de manière égale


def tableauT(Tmax, dt):
    n_t = np.floor(Tmax/dt).astype(int)
    return np.linspace(0, n_t*dt, n_t)