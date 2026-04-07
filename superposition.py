import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal


#/
# PARAMETRES
#/

L = 5       # L = longueur totale
n = 100     # n = nombre de discrétisation
omega = 1
p_list = [0, 1, 2]

# paramètres temporels
T = 1
dt = 0.0001
n_t = int(T / dt)

# Grille
dx = L / (n - 1)
x = -L/2 + np.arange(n) * dx
x_int = x[1:-1]     # Points intérieurs seulement, pour imposer psi=0 aux bords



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



#////
# I. Euler : Puit infini superposition d'états stationnaires
#////


# superposition de deux états stationnaires
psi0 = (1/np.sqrt(2)) * v_puit[:, 0] + (1/np.sqrt(2)) * v_puit[:, 1]
psi0 = psi0.astype(complex)

psi0_int = psi0[1:-1].copy()

# tableaux de stockage
psi_t_int = np.zeros((n_t + 1, len(x_int)), dtype=complex)
norme_t = np.zeros(n_t + 1)
t = np.arange(n_t + 1) * dt

# condition initiale
psi_t_int[0] = psi0_int
norme_t[0] = np.sum(np.abs(psi_t_int[0])**2) * dx

# boucle d'Euler explicite
for k in range(n_t):
    psi_t_int[k + 1] = euler_step(psi_t_int[k], V_puit_int, dx, dt)
    norme_t[k + 1] = np.sum(np.abs(psi_t_int[k + 1])**2) * dx

# reconstruction avec bords nuls
psi_t = np.zeros((n_t + 1, len(x)), dtype=complex)
psi_t[:, 1:-1] = psi_t_int


# Densité à différents instants
plt.figure()
for k in [0, n_t // 4, n_t // 2, n_t]:
    plt.plot(x, np.abs(psi_t[k])**2, label=rf"$t={t[k]:.3f}$")

plt.xlabel("x")
plt.ylabel(r"$|\psi(x,t)|^2$")
plt.title("Puit infini : évolution temporelle avec Euler")
plt.legend()
plt.tight_layout()


# Norme au cours du temps
plt.figure()
plt.plot(t, norme_t)
plt.xlabel("t")
plt.ylabel(r"$\int |\psi(x,t)|^2 dx$")
plt.title("Puit infini : évolution de la norme avec Euler")
plt.tight_layout()

plt.show()
