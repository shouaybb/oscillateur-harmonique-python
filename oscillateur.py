import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Paramètres physiques
m = 1.0      # masse (kg)
k = 10.0     # constante de raideur (N/m)
omega0 = np.sqrt(k / m)

# Conditions initiales : position x0 (m), vitesse v0 (m/s)
x0 = 1.0
v0 = 0.0
y0 = [x0, v0]

# Intervalle de temps
t_span = (0, 10)
t_eval = np.linspace(t_span[0], t_span[1], 1000)

# Équation différentielle : y = [x, v]
def oscillateur(t, y, c):
    x, v = y
    dxdt = v
    dvdt = -(c / m) * v - (k / m) * x
    return [dxdt, dvdt]

# Coefficients d'amortissement pour les 3 régimes
# Amortissement critique : c_crit = 2 * sqrt(k * m)
c_crit = 2 * np.sqrt(k * m)
c_sous = 0.5        # sous-amorti (pseudo-périodique)
c_sur = 2.0 * c_crit # sur-amorti (apériodique)

# Résolution numérique
sol_sous = solve_ivp(oscillateur, t_span, y0, args=(c_sous,), t_eval=t_eval)
sol_crit = solve_ivp(oscillateur, t_span, y0, args=(c_crit,), t_eval=t_eval)
sol_sur  = solve_ivp(oscillateur, t_span, y0, args=(c_sur,),  t_eval=t_eval)

# Calcul des énergies pour le régime sous-amorti
x_s = sol_sous.y[0]
v_s = sol_sous.y[1]
Ec = 0.5 * m * v_s**2          # Énergie cinétique
Ep = 0.5 * k * x_s**2          # Énergie potentielle
Em = Ec + Ep                   # Énergie mécanique

# Création des 3 graphiques
fig, axs = plt.subplots(3, 1, figsize=(9, 10))
fig.suptitle("Simulation d'un oscillateur harmonique amorti", fontsize=14, fontweight='bold')

# 1. Régimes temporels x(t)
axs[0].plot(sol_sous.t, sol_sous.y[0], label=f'Sous-amorti (c={c_sous})')
axs[0].plot(sol_crit.t, sol_crit.y[0], label=f'Critique (c={c_crit:.2f})', linestyle='--')
axs[0].plot(sol_sur.t,  sol_sur.y[0],  label=f'Sur-amorti (c={c_sur:.2f})', linestyle=':')
axs[0].set_title("1. Régimes temporels")
axs[0].set_xlabel("Temps (s)")
axs[0].set_ylabel("Position x(t) (m)")
axs[0].legend()
axs[0].grid(True)

# 2. Bilan énergétique (régime sous-amorti)
axs[1].plot(sol_sous.t, Ec, label='Énergie cinétique Ec')
axs[1].plot(sol_sous.t, Ep, label='Énergie potentielle Ep')
axs[1].plot(sol_sous.t, Em, label='Énergie mécanique Em', color='black', linewidth=2)
axs[1].set_title("2. Bilan énergétique (régime sous-amorti)")
axs[1].set_xlabel("Temps (s)")
axs[1].set_ylabel("Énergie (J)")
axs[1].legend()
axs[1].grid(True)

# 3. Portrait de phase v(x)
axs[2].plot(sol_sous.y[0], sol_sous.y[1], label='Sous-amorti')
axs[2].plot(sol_crit.y[0], sol_crit.y[1], label='Critique', linestyle='--')
axs[2].plot(sol_sur.y[0],  sol_sur.y[1],  label='Sur-amorti', linestyle=':')
axs[2].set_title("3. Portrait de phase")
axs[2].set_xlabel("Position x (m)")
axs[2].set_ylabel("Vitesse v (m/s)")
axs[2].legend()
axs[2].grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5)
plt.show()