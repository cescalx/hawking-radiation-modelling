import numpy as np
import matplotlib.pyplot as plt
import os
SAVE_PATH = "/Users/carolinaescalante/Desktop/Physics/project/BH project code/"

# ---- Dissertation Colour Scheme ----
PINK = "#d81b60"
BLUE = "#1e88e5"
STELLAR_PURPLE = "#FC7DAF"
SMBH_GREEN = "#4626b6"


#hawking tunneling probability 
def gamma(M,E):
    return np.exp(-8*np.pi*M*E)

#------------
# plot 1: gamma vs energy
#------------

M=1.0
E_vals= np.linspace(0,0.5,500)

Gamma_E=gamma(M, E_vals)

plt.figure(figsize=(8,6))
plt.plot(E_vals, Gamma_E, color=PINK, linewidth=2)
plt.xlabel("Energy E")
plt.ylabel("Tunnelling Probability Γ")
plt.title("Γ vs E (M=1)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "gamma_vs_E.png"), dpi=300)
plt.close()

#-------------
#plot2: gamma vs mass
#-------------

E_fixed=0.1
M_vals=np.linspace(0.5,5,500)

Gamma_M= gamma(M_vals, E_fixed)

plt.figure()
plt.plot(M_vals, Gamma_M, color=PINK, linewidth=2)
plt.xlabel("Black Hole Mass M")
plt.ylabel("Tunnelling Probability Γ")
plt.title("Γ vs M (E=0.1)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "gamma_vs_M.png"), dpi=300)
plt.close()

print("Plots saved successfully.")

#-------------
#black hole evaporation model 
#-------------

#physical constants (si units)
G= 6.67430e-11 #m^3 kg-1 s^-2
c=2.99792458e8 # m/s
hbar= 1.054571817e-34 #J*s
kB = 1.380649e-23  # Boltzmann constant (J/K)
M_sun = 1.98847e30 # Solar mass (kg)
seconds_in_year = 60*60*24*365

# mass loss coefficient
A = hbar * c**4 / (15360 * np.pi * G**2)

# lifetime coefficient (analytic result)
K = 5120 * np.pi * G**2 / (hbar * c**4)

def evaporation_time(M):
    return K * M**3


#-------------
# plot 3: evaporation time vs mass
#-------------

M_vals_evap=np.logspace(5,30,500) #kg
t_vals= evaporation_time(M_vals_evap)

M_vals_solar = M_vals_evap / M_sun
t_vals_years = t_vals / seconds_in_year

plt.figure()
plt.loglog(M_vals_solar, t_vals_years, color=PINK, linewidth=2)
plt.xlabel("Initial Mass (Solar Masses $M_\\odot$)")
plt.ylabel("Evaporation Time (years)")
plt.title("Black Hole Evaporation Time vs Initial Mass")
plt.grid(True, which="both")
plt.savefig(os.path.join(SAVE_PATH, "evaporation_time_vs_mass.png"), dpi=300)
plt.close()

# ---- Scaling check: τ ∝ M^(3) ----
logM = np.log10(M_vals_evap)
logt = np.log10(t_vals)

slope_tau, _ = np.polyfit(logM, logt, 1)

print("Evaporation time scaling exponent ≈", slope_tau)


# -----------------------------
# CLEAN lifetime vs mass plot (poster-ready)
# -----------------------------

M_vals_clean = np.logspace(-18, 9, 200) * M_sun  # from primordial to supermassive BH (in kg)
tau_clean = evaporation_time(M_vals_clean)
M_vals_clean_solar = M_vals_clean / M_sun

plt.figure(figsize=(8,6))
plt.loglog(M_vals_clean_solar, tau_clean, color=PINK, linewidth=2)

# Astrophysical reference markers
plt.axvline(10, color=STELLAR_PURPLE, linestyle="--", linewidth=2, label="Stellar BH (~10 $M_\\odot$)")
plt.axvline(1e6, color=SMBH_GREEN, linestyle="--", linewidth=2, label="SMBH (~10^6 $M_\\odot$)")

plt.xlabel("Black Hole Mass (Solar Masses $M_\\odot$)")
plt.ylabel("Lifetime τ (seconds)")
plt.title("Black Hole Lifetime vs Mass")
plt.legend()

plt.grid(True, which="both")

plt.savefig(os.path.join(SAVE_PATH, "lifetime_vs_mass_clean.png"), dpi=300)
plt.close()


# Mass evolution from differential equation
def mass_evolution(M0, t):
    M_cubed = M0**3 - 3*A*t
    M_cubed = np.maximum(M_cubed, 0)
    return M_cubed**(1/3)

# Evaporation rate |dM/dt|
def evaporation_rate(M):
    M_safe = np.maximum(M, 1e-20)   # prevent division by zero
    return A / M_safe**2


# -----------------------------
# Plot 4A: Mass evolution (Small BH)
# -----------------------------

M0_small = 1e5  # kg
t_max_small = evaporation_time(M0_small)

t_small = np.linspace(0, 0.999*t_max_small, 500)
M_small = mass_evolution(M0_small, t_small)
rate_small = evaporation_rate(M_small)


plt.figure()
plt.plot(t_small, M_small, color=PINK, linewidth=2)
plt.xlabel("Time (seconds)")
plt.ylabel("Mass (kg)")
plt.title("Mass Evolution (M0 = 1e5 kg)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "mass_evolution_small.png"), dpi=300)
plt.close()

plt.figure()
plt.plot(t_small, rate_small, color=PINK, linewidth=2)
plt.xlabel("Time (seconds)")
plt.ylabel("|dM/dt| (kg/s)")
plt.title("Evaporation Rate (M0 = 1e5 kg)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "evaporation_rate_small.png"), dpi=300)
plt.close()



# -----------------------------
# Plot 4B: Mass evolution (Primordial-scale BH)
# -----------------------------

M0_large = 1e12  # kg
t_max_large = evaporation_time(M0_large)

t_large = np.linspace(0, 0.999*t_max_large, 500)
M_large = mass_evolution(M0_large, t_large)
rate_large = evaporation_rate(M_large)


plt.figure()
plt.plot(t_large, M_large, color=BLUE, linewidth=2)
plt.xlabel("Time (seconds)")
plt.ylabel("Mass (kg)")
plt.title("Mass Evolution (M0 = 1e12 kg)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "mass_evolution_large.png"), dpi=300)
plt.close()

plt.figure()
plt.plot(t_large, rate_large, color=BLUE, linewidth=2)
plt.xlabel("Time (seconds)")
plt.ylabel("|dM/dt| (kg/s)")
plt.title("Evaporation Rate (M0 = 1e12 kg)")
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "evaporation_rate_large.png"), dpi=300)
plt.close()



# -----------------------------
# Hawking Temperature vs Mass
# -----------------------------

def hawking_temperature(M):
    return hbar * c**3 / (8 * np.pi * G * M * kB)

M_temp = np.logspace(5, 30, 500)
T_vals = hawking_temperature(M_temp)

M_temp_solar = M_temp / M_sun

plt.figure()
plt.loglog(M_temp_solar, T_vals, color=PINK, linewidth=2)
plt.xlabel("Black Hole Mass (Solar Masses $M_\\odot$)")
plt.ylabel("Temperature (K)")
plt.title("Hawking Temperature vs Mass")
plt.grid(True, which="both")
plt.savefig(os.path.join(SAVE_PATH, "temperature_vs_mass.png"), dpi=300)
plt.close()

# ---- Scaling check: T ∝ M^(-1) ----
logM = np.log10(M_temp)
logT = np.log10(T_vals)


slope_T, _ = np.polyfit(logM, logT, 1)

print("Temperature scaling exponent ≈", slope_T)



# -----------------------------
# hawking luminosity vs mass
# -----------------------------

def hawking_luminosity(M):
    return hbar * c**6 / (15360 * np.pi * G**2 * M**2)

L_vals = hawking_luminosity(M_temp)

plt.figure()
plt.loglog(M_temp_solar, L_vals, color=BLUE, linewidth=2)
plt.xlabel("Black Hole Mass (Solar Masses $M_\\odot$)")
plt.ylabel("Luminosity (Watts)")
plt.title("Hawking Luminosity vs Mass")
plt.grid(True, which="both")
plt.savefig(os.path.join(SAVE_PATH, "luminosity_vs_mass.png"), dpi=300)
plt.close()

# -----------------------------
# Combined scaling plot: Temperature, Luminosity, Lifetime vs Mass
# -----------------------------

# use astrophysically meaningful mass range: primordial → supermassive BH
M_plot = np.logspace(-18, 9, 500) * M_sun
M_plot_solar = M_plot / M_sun

T_plot = hawking_temperature(M_plot)
L_plot = hawking_luminosity(M_plot)
tau_plot = evaporation_time(M_plot) / seconds_in_year  # convert to years

# normalize so they can appear on the same graph
T_norm = T_plot / np.max(T_plot)
L_norm = L_plot / np.max(L_plot)
tau_norm = tau_plot / np.max(tau_plot)

plt.figure()

plt.loglog(M_plot_solar, T_norm, color=PINK, linewidth=3, label="Temperature ∝ M⁻¹")
plt.loglog(M_plot_solar, L_norm, color=BLUE, linewidth=3, label="Luminosity ∝ M⁻²")
plt.loglog(M_plot_solar, tau_norm, color="black", linewidth=1.5, linestyle="-", label="Lifetime ∝ M³")

# mark important astrophysical mass scales
plt.axvline(10, color=STELLAR_PURPLE, linestyle="--", linewidth=2, label="Stellar BH scale (~10 $M_\\odot$)")
plt.axvline(1e6, color=SMBH_GREEN, linestyle="--", linewidth=2, label="Supermassive BH scale (~10⁶ $M_\\odot$)")

plt.xlabel("Black Hole Mass (Solar Masses $M_\\odot$)")
plt.ylabel("Normalized Quantity")
plt.title("Black Hole Scaling Laws")
# smaller legend placed inside plot (middle-left region)
plt.legend(loc="center left",
           bbox_to_anchor=(0,0.56),
           fontsize=8,
           framealpha=0.8,
           handlelength=1.2,
           handletextpad=0.6)
plt.grid(True, which="both")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_PATH, "bh_scaling_relations.png"), dpi=300)
plt.close()

# ---- scaling check:L ∝ M^(-2) ----
logM = np.log10(M_temp)
logL = np.log10(L_vals)


slope_L, _ = np.polyfit(logM, logL, 1)



#-----test-------

plt.figure()
plt.plot(t_small/t_max_small, M_small/M0_small, color=PINK, linewidth=2, label="M0 = 1e5 kg")
plt.plot(t_large/t_max_large, M_large/M0_large, color=BLUE, linewidth=2, linestyle="--", label="M0 = 1e12 kg")

plt.xlabel("Fraction of Lifetime")
plt.ylabel("Fractional Mass Remaining")
plt.title("Normalized Mass Evolution")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "mass_evolution_comparison.png"), dpi=300)
plt.close()


plt.figure()

plt.semilogy(t_small/t_max_small,
             rate_small/np.max(rate_small),
             color=PINK,
             linewidth=2,
             label="1e5 kg",
             alpha=0.8)

plt.semilogy(t_large/t_max_large,
             rate_large/np.max(rate_large),
             color=BLUE,
             linewidth=2,
             linestyle="--",
             label="1e12 kg",
             alpha=0.8)

plt.xlabel("Fraction of Lifetime")
plt.ylabel("Normalized |dM/dt|")
plt.title("Evaporation Rate Comparison (Log Scale)")
plt.legend()
plt.grid(True, which="both")
plt.savefig(os.path.join(SAVE_PATH, "evaporation_rate_comparison_log.png"), dpi=300)
plt.close()


plt.figure()
plt.loglog(M_temp, T_vals/np.max(T_vals), color=PINK, linewidth=2, label="Temperature (normalized)")
plt.loglog(M_temp, L_vals/np.max(L_vals), color=BLUE, linewidth=2, label="Luminosity (normalized)")

plt.xlabel("Mass (kg)")
plt.ylabel("Normalized Quantity")
plt.title("Temperature vs Luminosity Scaling")
plt.legend()
plt.grid(True, which="both")
plt.savefig(os.path.join(SAVE_PATH, "temperature_luminosity_comparison.png"), dpi=300)
plt.close()

# ---------------
# Temperature evolution during evaporation
# ---------------

T_small = hawking_temperature(M_small)
T_large = hawking_temperature(M_large)

plt.figure()
plt.plot(t_small/t_max_small, T_small/np.max(T_small), color=PINK, linewidth=2, label="M0 = 1e5 kg")
plt.plot(t_large/t_max_large, T_large/np.max(T_large), color=BLUE, linewidth=2, linestyle="--", label="M0 = 1e12 kg")

plt.xlabel("Fraction of Lifetime")
plt.ylabel("Normalized Temperature")
plt.title("Hawking Temperature During Evaporation")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(SAVE_PATH, "temperature_evolution_comparison.png"), dpi=300)
plt.close()


#-----------

print("Luminosity scaling exponent ≈", slope_L)


print("Temperature and luminosity plots saved.")


print("Lifetime (1e5 kg) =", t_max_small, "seconds")
print("Lifetime (1e12 kg) =", t_max_large, "seconds")

print("Lifetime (1e5 kg) =", t_max_small / seconds_in_year, "years")
print("Lifetime (1e12 kg) =", t_max_large / seconds_in_year, "years")
