import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# MODELE UNIQUAC POUR UN MELANGE BINAIRE
# ============================================================
# UNIQUAC = UNIversal QUAsi-Chemical model
# Ce modèle permet de calculer les coefficients d’activité
# dans des mélanges liquides non idéaux.
#
# Le modèle est basé sur deux contributions :
# 1) une contribution COMBINATOIRE (entropique)
#    -> taille et forme des molécules
# 2) une contribution RESIDUELLE (enthalpique)
#    -> interactions énergétiques entre molécules
# ============================================================


def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21):
    """
    Calcule les coefficients d'activité gamma1 et gamma2
    selon le modèle UNIQUAC pour un mélange binaire.
    """

    # --------------------------------------------------------
    # Paramètres généraux du modèle
    # --------------------------------------------------------
    z = 10        # Nombre de coordination (constante UNIQUAC)
    x2 = 1 - x1   # Fraction molaire du composant 2

    # --------------------------------------------------------
    # FRACTIONS VOLUMIQUES (phi)
    # phi_i représente la fraction du volume total occupée
    # par le composant i dans le mélange.
    # Elle dépend du volume moléculaire r_i.
    # --------------------------------------------------------
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    # --------------------------------------------------------
    # FRACTIONS DE SURFACE (theta)
    # theta_i représente la fraction de surface exposée
    # par le composant i dans le mélange.
    # Elle dépend du paramètre de surface q_i.
    # --------------------------------------------------------
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # --------------------------------------------------------
    # PARAMETRES l_i (forme moléculaire)
    # Ces paramètres corrigent la contribution entropique
    # en tenant compte de la différence entre volume et surface.
    # --------------------------------------------------------
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # --------------------------------------------------------
    # PARTIE COMBINATOIRE DE ln(gamma)
    # Cette partie décrit l'effet de la taille et de la forme
    # des molécules (entropie de mélange).
    # --------------------------------------------------------
    ln_gamma1_comb = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    )

    ln_gamma2_comb = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    )

    # --------------------------------------------------------
    # PARAMETRES tau_ij
    # tau_ij représente l'interaction énergétique
    # entre les molécules i et j.
    # Dépend de la température.
    # --------------------------------------------------------
    tau12 = np.exp(-a12 / T)
    tau21 = np.exp(-a21 / T)

    # --------------------------------------------------------
    # PARTIE RESIDUELLE DE ln(gamma)
    # Cette partie décrit les interactions moléculaires réelles :
    # polarité, liaisons hydrogène, affinité chimique, etc.
    # --------------------------------------------------------
    ln_gamma1_res = q1 * (
        1
        - np.log(theta1 + theta2 * tau21)
        - theta1 / (theta1 + theta2 * tau21)
        - theta2 * tau12 / (theta2 + theta1 * tau12)
    )

    ln_gamma2_res = q2 * (
        1
        - np.log(theta2 + theta1 * tau12)
        - theta2 / (theta2 + theta1 * tau12)
        - theta1 * tau21 / (theta1 + theta2 * tau21)
    )

    # --------------------------------------------------------
    # COEFFICIENTS D’ACTIVITE TOTAUX
    # gamma_i = exp(ln_gamma_comb + ln_gamma_res)
    # --------------------------------------------------------
    gamma1 = np.exp(ln_gamma1_comb + ln_gamma1_res)
    gamma2 = np.exp(ln_gamma2_comb + ln_gamma2_res)

    return gamma1, gamma2


# ============================================================
# APPLICATION : ACETONE (1) - CHLOROFORME (2)
# ============================================================
T = 323.15  # Température (K) = 50 °C

# Paramètres UNIQUAC (issus de la littérature)
r1, q1 = 2.574, 2.336      # Acétone
r2, q2 = 2.870, 2.410      # Chloroforme
a12, a21 = -52.39, 340.35  # Paramètres énergétiques (K)

# Domaine de composition
x1_range = np.linspace(0.001, 0.999, 100)

# Calcul des coefficients d'activité
gamma1_vals, gamma2_vals = uniquac_binary(
    x1_range, T, r1, r2, q1, q2, a12, a21
)

# ============================================================
# AFFICHAGE NUMERIQUE
# ============================================================
print("Résultats UNIQUAC – Acétone (1) / Chloroforme (2)")
print("=" * 60)
print(f"{'x_acetone':<12} {'gamma1':<15} {'gamma2':<15}")
print("-" * 60)

# Affichage de quelques points
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")

# ============================================================
# GRAPHES
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Coefficients d'activité
ax1.plot(x1_range, gamma1_vals, label="Acétone")
ax1.plot(x1_range, gamma2_vals, label="Chloroforme")
ax1.axhline(1, linestyle="--")
ax1.set_xlabel("Fraction molaire Acétone")
ax1.set_ylabel("Coefficient d'activité")
ax1.set_title("UNIQUAC – Coefficients d'activité")
ax1.legend()
ax1.grid(alpha=0.3)

# Energie de Gibbs excédentaire approximée
GE_RT = x1_range * (1 - x1_range) * (
    np.log(gamma1_vals) + np.log(gamma2_vals)
)

ax2.plot(x1_range, GE_RT)
ax2.axhline(0)
ax2.set_xlabel("Fraction molaire Acétone")
ax2.set_ylabel(r"$G^E / RT$")
ax2.set_title("Energie de Gibbs excédentaire")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show(block=False)
plt.pause(0.1)