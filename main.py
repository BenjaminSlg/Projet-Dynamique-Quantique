import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from rk4 import rk4


# /*-----------------------------------------
# PARAMETRES
# ----------------------------------------*/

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


#/
# ETUDE POTENTIEL HARMONIQUE
#/


"""# Potentiel harmonique
V_harmo_int = potentiel_harmonique(x_int)
d_harmo, e_harmo, w_harmo, v_harmo_int = diagonalise(V_harmo_int, dx)
# Reconstruction avec bords nuls sur la boîte numérique
v_harmo = reconstruit_avec_bords_nuls(v_harmo_int)
"""


#/
# AFFICHAGE PUITS INFINI
#/


# Fonction d'onde
plt.figure()
for p in p_list:
    plt.plot(x, v_puit[:, p], label=rf"num $p={p}$")
    plt.plot(x, psi_theo[:, p], "--", label=rf"ana $p={p}$")

plt.xlabel("x")
plt.ylabel(r"$\psi_p(x)$")
plt.title(r"Puit infini : fonctions d’onde numérique et analytique")
plt.legend()
plt.tight_layout()


# Densité de probabilité
plt.figure()
for p in p_list:
    psi = v_puit[:, p]     # vecteur propre p (colonne p)
    densite = psi**2
    plt.plot(x, densite + w_puit[p], label=rf"num $p={p}$")        # Afficher les énergies : $E_p={w_puit[p]:.3f}$
    plt.plot(x, dens_psi_theo[:, p] + E_theo[p], "--", label=rf"ana $p={p}$")

plt.xlabel("x")
plt.ylabel(r"$E_p + |\psi_p(x)|^2$")
plt.title(r"Puit infini : Densité de probabilité numérique et analytique")
plt.legend(loc='center', bbox_to_anchor=(0.5, 0.65))
plt.tight_layout()


plt.show()


# Tableau des valeurs des énergies propres numérique et analytique
print("\nComparaison des énergies numériques et analytiques")
print(f"{'p':>3} | {'E_num':>12} | {'E_ana':>12} | {'écart':>12}")
print("-" * 49)

for p in p_list:
    E_num = w_puit[p]
    E_ana = E_theo[p]
    ecart = abs(E_num - E_ana)

    print(f"{p:>3} | {E_num:12.4f} | {E_ana:12.4f} | {ecart:12.4f}")



#////
# PARTIE 2 : DYNAMIQUE tempsORELLE
#////

#/ 
# CALCUL DES MOYENNES D'OPERATEUR
#/

def moyenne_x(psi, x, dx):
    return np.sum(x * (psi**2)) * dx


def calcul_p(psi, dx):
    p_moy = np.zeros_like(psi, dtype=complex)
    p_moy[1:-1] = -1j * (psi[2:] - psi[:-2]) / (2 * dx)
    return p_moy


def moyenne_p(psi, dx):
    p_moy = calcul_p(psi, dx)
    return np.real(np.sum(np.conj(psi) * p_moy) * dx)


def moyenne_H(psi_int, V, dx):
    Hpsi = calcul_Hpsi(psi_int, V, dx)
    return np.real(np.sum(np.conj(psi_int) * Hpsi) * dx)


# Tableau pour les stocker 
x_moy_t = np.zeros(n_t + 1)
p_moy_t = np.zeros(n_t + 1)
H_moy_t = np.zeros(n_t + 1)



#////
# I. Euler : Puit infini
#////



psi0 = v_puit[:, 0].astype(complex)     # choix de l'état initial avant évolution tempsorelle (p=0 : état fondamental)

psi0_int = psi0[1:-1].copy()        # on retire les bords du vecteur propre



""" # Pour une superposition on fait : 

# superposition de deux états stationnaires

psi0 = (1/np.sqrt(2)) * v_puit[:, 0] + (1/np.sqrt(2)) * v_puit[:, 1]
psi0 = psi0.astype(complex)

psi0_int = psi0[1:-1].copy()
"""


# tableaux de stockage
psi_t_int = np.zeros((n_t + 1, len(x_int)), dtype=complex)
norme_t = np.zeros(n_t + 1)
t = np.arange(n_t + 1) * dt


# condition initiale
psi_t_int[0] = psi0_int
norme_t[0] = np.sum(np.abs(psi_t_int[0])**2) * dx


# boucle d'Euler explicite et calcul des moyennes des opérateurs
for k in range(n_t):
    psi_t_int[k + 1] = euler_step(psi_t_int[k], V_puit_int, dx, dt)
    norme_t[k + 1] = np.sum(np.abs(psi_t_int[k + 1])**2) * dx

    psi_temps = np.zeros(len(x), dtype=complex)
    psi_temps[1:-1] = psi_t_int[k + 1]      # Il manque les bords dans la boucle donc on refait un tableau avec les bords

    x_moy_t[k + 1] = moyenne_x(psi_temps, x, dx)
    p_moy_t[k + 1] = moyenne_p(psi_temps, dx)
    H_moy_t[k + 1] = moyenne_H(psi_t_int[k + 1], V_puit_int, dx)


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
plt.title("Puit infini : évolution tempsorelle avec Euler")
plt.legend()
plt.tight_layout()


# Norme au cours du tempss
plt.figure()
plt.plot(t, norme_t)
plt.xlabel("t")
plt.ylabel(r"$\int |\psi(x,t)|^2 dx$")
plt.title("Puit infini : évolution de la norme avec Euler")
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

plt.show()


#print(v_puit[0,0], v_puit[-1,0])    # Juste pour vérifier les conditions aux bords


"""# Affichage puit harmonique
plt.figure()
for p in p_list:
    psi = v_harmo[:, p]     # vecteur propre p (colonne p)
    dens = psi**2
    plt.plot(x, dens + w_harmo[p], label=rf"$p={p}$, $E_p={w_harmo[p]:.3f}$")

plt.xlabel("x")
plt.ylabel(r"$E_p + |\psi_p(x)|^2$")
plt.title(r"Puit harmonique : 3 premières fonctions d’onde $|\psi|^2$ (n=100, L=5)")
plt.legend(loc='center', bbox_to_anchor=(0.5, 0.65))
plt.tight_layout()
plt.show()
"""