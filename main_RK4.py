import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from rk4 import rk4


#/
# PARAMETRES
#/


L = 5       # L = longueur totale
n = 100     # n = nombre de discrétisation
omega = 1
p_list = [0, 1, 2]

# Grille
dx = L / (n - 1)
x = -L/2 + np.arange(n) * dx
x_int = x[1:-1]     # Points intérieurs seulement, pour imposer psi=0 aux bords

# paramètres temporels
T = 1
dt = 0.0001
n_t = int(T / dt)

# paramètres paquet d'onde 
x0 = -1
sigma = 0.3
k0 = 10



#////
# PARTIE 1 : ETATS STATIONNAIRES
#////



#/
# POTENTIELS
#/


def potentiel_puit_infini(x):
    x = np.asarray(x)
    return np.zeros_like(x)


def potentiel_harmonique(x):
    x = np.asarray(x)
    return 0.5 * x**2 * omega**2


#/
# OUTILS NUMERIQUE
#/


# Construction de la matrice tridiagonal du Hamiltonien
def matrice_H(V, dx):
    n_loc = V.size
    d = 1 / dx**2 + V       # d = diagonale principale
    e = (-1 / (2 * dx**2)) * np.ones(n_loc - 1)     # e = sur/sous-diagonale
    return d, e


# diagonalisation (w, v)
def diagonalise(V, dx):
    d, e = matrice_H(V, dx)
    w, v = eigh_tridiagonal(d, e)   # w = valeurs propres (énergies) et v = vecteurs propres
    return d, e, w, v


# Normalisation vecteur
def normalize(m, delta_x):
    m /= np.linalg.norm(m, axis=0)
    m /= np.sqrt(delta_x)
    return m


def reconstruit_avec_bords_nuls(v_int):
    n_int, n_etats = v_int.shape
    v_complet = np.zeros((n_int + 2, n_etats), dtype=v_int.dtype)
    v_complet[1:-1, :] = v_int
    return v_complet


# Application du Hamiltonien sur psi_int
def calcul_Hpsi(psi_int, V, dx):
    n_loc = len(psi_int)
    Hpsi = np.zeros(n_loc, dtype=complex)

    Hpsi[1:-1] = (
        -(1 / (2 * dx**2)) * (psi_int[2:] - 2 * psi_int[1:-1] + psi_int[:-2])
        + V[1:-1] * psi_int[1:-1]
    )

    Hpsi[0] = (
        -(1 / (2 * dx**2)) * (psi_int[1] - 2 * psi_int[0])
        + V[0] * psi_int[0]
    )

    Hpsi[-1] = (
        -(1 / (2 * dx**2)) * (-2 * psi_int[-1] + psi_int[-2])
        + V[-1] * psi_int[-1]
    )

    return Hpsi


# Un pas d'Euler explicite
def euler_step(psi_int, V, dx, dt):
    return psi_int - 1j * dt * calcul_Hpsi(psi_int, V, dx)

# Fonction dérive pour RK4
def deriv_schrodinger(t, psi_int, params):
    V = params["V"]
    dx = params["dx"]
    return -1j * calcul_Hpsi(psi_int, V, dx)


def rk4_step(t, psi_int, V, dx, dt):
    params = {"V": V, "dx": dx}
    return rk4(t, dt, psi_int, deriv_schrodinger, params)


#/
# ETUDE PUITS INFINI
#/


# Puits infini
V_puit_int = potentiel_puit_infini(x_int)
d_puit, e_puit, w_puit, v_puit_int = diagonalise(V_puit_int, dx)
# Reconstruction avec bords nuls
v_puit = reconstruit_avec_bords_nuls(v_puit_int)


# Puits infini théorique
p = np.arange(n)
psi_theo = np.zeros((len(x), len(p)))
for k in p:
    psi_theo[:, k] = np.sqrt(2 / L) * np.sin((k + 1) * np.pi * (x + L/2) / L)

E_theo = (np.pi * (p + 1) / L)**2 / 2
dens_psi_theo = psi_theo**2


# Normaliser les vecteurs propres (colonnes)
v_puit = normalize(v_puit, dx)      # v : matrice des vecteurs propres normalisés
#v_harmo = normalize(v_harmo, dx)


# Ajustement du signe des états numériques (les valeurs propres sont au signe près)
for p in p_list:
    if np.sum(v_puit[:, p] * psi_theo[:, p]) < 0:
        v_puit[:, p] *= -1




#////
# PARTIE 2 : DYNAMIQUE TEMPORELLE
#////



#/ 
# CALCUL DES MOYENNES D'OPERATEUR
#/

def moyenne_x(psi, x, dx):      # ⟨x⟩
    return np.real(np.sum(x * np.abs(psi)**2) * dx)


def calcul_p(psi, dx):      # p
    p_moy = np.zeros_like(psi, dtype=complex)
    p_moy[1:-1] = -1j * (psi[2:] - psi[:-2]) / (2 * dx)
    return p_moy


def moyenne_p(psi, dx):     # ⟨p⟩
    p_moy = calcul_p(psi, dx)
    return np.real(np.sum(np.conj(psi) * p_moy) * dx)


def moyenne_H(psi_int, V, dx):      # ⟨H⟩
    Hpsi = calcul_Hpsi(psi_int, V, dx)
    return np.real(np.sum(np.conj(psi_int) * Hpsi) * dx)


def moyenne_x2(psi, x, dx):     # ⟨x^2⟩
    return np.real(np.sum((x**2) * np.abs(psi)**2) * dx)


# Tableau pour les stocker 
x_moy_t = np.zeros(n_t + 1)
p_moy_t = np.zeros(n_t + 1)
H_moy_t = np.zeros(n_t + 1)
largeur_t = np.zeros(n_t + 1)       # Pour paquet d'onde



#////
# I. RK4 : Puit infini
#////


# tableaux de stockage
psi_t_int = np.zeros((n_t + 1, len(x_int)), dtype=complex)
norme_t = np.zeros(n_t + 1)
t = np.arange(n_t + 1) * dt


""" # Pour un état stationnaire :

psi0 = v_puit[:, 0].astype(complex)     # choix de l'état initial avant évolution tempsorelle (p=0 : état fondamental)

psi0_int = psi0[1:-1].copy()        # on retire les bords du vecteur propre

# Fin état stationnaire
"""


""" # Pour une superposition de deux états stationnaires :

psi0 = (1/np.sqrt(2)) * v_puit[:, 0] + (1/np.sqrt(2)) * v_puit[:, 1]
psi0 = psi0.astype(complex)

psi0_int = psi0[1:-1].copy()

# Fin superposition
"""


"""# Pour un paquet d'onde Gaussien :

psi0 = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * x)
psi0[0] = 0
psi0[-1] = 0
psi0 = psi0.astype(complex)

# normalisation
psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

# points intérieurs
psi0_int = psi0[1:-1].copy()

# Largeur analytique du paquet d'onde
delta_x0 = sigma / np.sqrt(2)
largeur_analytique = delta_x0 * np.sqrt(1 + t**2 / (4 * delta_x0**4))

# Fin paquet d'onde
"""

# Pour 2 paquets d'onde Gaussien 

psi_gauche = np.exp(-(x + x0)**2 / (2 * sigma**2)) * np.exp(1j * k0 * x)
psi_droite = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(-1j * k0 * x)

psi0 = psi_gauche + psi_droite
psi0[0] = 0
psi0[-1] = 0
psi0 = psi0.astype(complex)

psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx)

psi0_int = psi0[1:-1].copy()

# Fin 2 paquets d'onde

# condition initiale
psi_t_int[0] = psi0_int
norme_t[0] = np.sum(np.abs(psi_t_int[0])**2) * dx

psi_temps0 = np.zeros(len(x), dtype=complex)        # Important pour pas démarer à 0 (car x différent de 0)
psi_temps0[1:-1] = psi_t_int[0]

x_moy_t[0] = moyenne_x(psi_temps0, x, dx)
p_moy_t[0] = moyenne_p(psi_temps0, dx)
H_moy_t[0] = moyenne_H(psi_t_int[0], V_puit_int, dx)

x2_moy_0 = moyenne_x2(psi_temps0, x, dx)
largeur_t[0] = np.sqrt(x2_moy_0 - x_moy_t[0]**2)


# RK4 et calcul des moyennes des opérateurs
for k in range(n_t):
    psi_t_int[k + 1] = rk4_step(t[k], psi_t_int[k], V_puit_int, dx, dt)
    norme_t[k + 1] = np.sum(np.abs(psi_t_int[k + 1])**2) * dx

    psi_temps = np.zeros(len(x), dtype=complex)
    psi_temps[1:-1] = psi_t_int[k + 1]

    x_moy_t[k + 1] = moyenne_x(psi_temps, x, dx)
    p_moy_t[k + 1] = moyenne_p(psi_temps, dx)
    H_moy_t[k + 1] = moyenne_H(psi_t_int[k + 1], V_puit_int, dx)

    x2_moy = moyenne_x2(psi_temps, x, dx)
    largeur_t[k + 1] = np.sqrt(x2_moy - x_moy_t[k + 1]**2)


# reconstruction avec bords nuls
psi_t = np.zeros((n_t + 1, len(x)), dtype=complex)
psi_t[:, 1:-1] = psi_t_int



#/
# AFFICHAGE 
#/


# Densité à différents instants
plt.figure()
for k in [0, n_t // 4, n_t // 2, n_t]:
    plt.plot(x, np.abs(psi_t[k])**2, label=rf"$t={t[k]:.3f}$")

plt.xlabel("x")
plt.ylabel(r"$|\psi(x,t)|^2$")
plt.title("Puit infini : évolution temporelle avec RK4")
plt.legend()
plt.tight_layout()


# Norme au cours du tempss
plt.figure()
plt.plot(t, norme_t)
plt.xlabel("t")
plt.ylabel(r"$\int |\psi(x,t)|^2 dx$")
plt.title("Puit infini : évolution de la norme avec RK4")
plt.tight_layout()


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

"""# Largeur paquet d'onde au cours du temps
plt.figure()
plt.plot(t, largeur_t, label="numérique")
plt.plot(t, largeur_analytique, "--", label="analytique libre")
plt.xlabel("t")
plt.ylabel(r"$\Delta x(t)$")
plt.title("Évolution de la largeur du paquet d'onde")
plt.legend()
plt.tight_layout()
"""
plt.show()
