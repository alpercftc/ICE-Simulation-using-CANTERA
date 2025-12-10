import cantera as ct
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

# Workaround to support both Numpy 1.x and 2.4.0+
trapezoid = getattr(np, "trapezoid", None) or np.trapz

####################################################################
#########################      INPUT      ##########################
####################################################################
# reaction mechanism, kinetics type and compositions
reaction_mechanism = 'nDodecane_Reitz.yaml'
phase_name = 'nDodecane_IG'
comp_air = 'o2:1, n2:3.76'
comp_fuel = 'c12h26:1'

reaction_mechanism = 'Aalto75.yaml'
phase_name = 'gas'
comp_air = 'O2:1, N2:3.76'
comp_fuel = 'NC12H26:1'

sonuc = "results.xlsx"

f = 1100. / 60.  # engine speed [1/s] (1100 rpm)
V_H = 0.000765  # displaced volume [m**3]
epsilon = 19.  # compression ratio [-]
d_piston = 0.090  # piston diameter [m]

# turbocharger temperature, pressure, and composition
T_inlet = 300.  # K
p_inlet = 1.01325e5  # Pa
comp_inlet = comp_air

# outlet pressure
p_outlet = 1.2e5  # Pa

# fuel properties (gaseous!)
T_injector = 300.  # K
p_injector = 16e5  # Pa
comp_injector = comp_fuel

# ambient properties
T_ambient = 300.  # K
p_ambient = 1.01325e5  # Pa
comp_ambient = comp_air

# Inlet valve friction coefficient, open and close timings
inlet_valve_coeff = 1.e-6
inlet_open = 0. / 180. * np.pi
inlet_close = 240. / 180. * np.pi

# Outlet valve friction coefficient, open and close timings
outlet_valve_coeff = 1.e-3
outlet_open = 515. / 180 * np.pi
outlet_close = 0. / 180. * np.pi

# Fuel mass, injector open and close timings
injector_open = 340 / 180. * np.pi
injector_close = 390. / 180. * np.pi
injector_mass = 2.8824e-5  # kg


# Simulation time and parameters
sim_n_revolutions = 8
delta_T_max = 50.
rtol = 1.e-12
atol = 1.e-16

####################################################################
############# Set up IC engine Parameters and Functions ############
####################################################################
V_oT = V_H / (epsilon - 1.)
A_piston = .25 * np.pi * d_piston ** 2
stroke = V_H / A_piston

def crank_angle(t):
    """Convert time to crank angle"""
    return np.remainder(2 * np.pi * f * t, 4 * np.pi)


def piston_speed(t):
    """Approximate piston speed with sinusoidal velocity profile"""
    return - stroke / 2 * 2 * np.pi * f * np.sin(crank_angle(t))

####################################################################
################### Set up Reactor Network #########################
####################################################################
# load reaction mechanism
gas = ct.Solution(reaction_mechanism, phase_name)

# define initial state and set up reactor
gas.TPX = T_inlet, p_inlet, comp_inlet
cyl = ct.IdealGasReactor(gas, clone=True)
cyl.volume = V_oT

# define inlet state
gas.TPX = T_inlet, p_inlet, comp_inlet
# Note: The previous line is technically not needed as the state of the gas object is
# already set correctly; change if inlet state is different from the reactor state.
inlet = ct.Reservoir(gas, clone=True)

# inlet valve
inlet_valve = ct.Valve(inlet, cyl)
inlet_delta = np.mod(inlet_close - inlet_open, 4 * np.pi)
inlet_valve.valve_coeff = inlet_valve_coeff
inlet_valve.time_function = (
    lambda t: np.mod(crank_angle(t) - inlet_open, 4 * np.pi) < inlet_delta)

# define injector state (gaseous!)
gas.TPX = T_injector, p_injector, comp_injector
injector = ct.Reservoir(gas, clone=True)

# injector is modeled as a mass flow controller
injector_mfc = ct.MassFlowController(injector, cyl)
injector_delta = np.mod(injector_close - injector_open, 4 * np.pi)
injector_t_open = (injector_close - injector_open) / 2. / np.pi / f
injector_mfc.mass_flow_coeff = injector_mass / injector_t_open
injector_mfc.time_function = (
    lambda t: np.mod(crank_angle(t) - injector_open, 4 * np.pi) < injector_delta)

# define outlet pressure (temperature and composition don't matter)
gas.TPX = T_ambient, p_outlet, comp_ambient
outlet = ct.Reservoir(gas, clone=True)

# outlet valve
outlet_valve = ct.Valve(cyl, outlet)
outlet_delta = np.mod(outlet_close - outlet_open, 4 * np.pi)
outlet_valve.valve_coeff = outlet_valve_coeff
outlet_valve.time_function = (
    lambda t: np.mod(crank_angle(t) - outlet_open, 4 * np.pi) < outlet_delta)

# define ambient pressure (temperature and composition don't matter)
gas.TPX = T_ambient, p_ambient, comp_ambient
ambient_air = ct.Reservoir(gas, clone=True)

# piston is modeled as a moving wall
piston = ct.Wall(ambient_air, cyl)
piston.area = A_piston
piston.velocity = piston_speed

# create a reactor network containing the cylinder and limit advance step
sim = ct.ReactorNet([cyl])
sim.rtol, sim.atol = rtol, atol
cyl.set_advance_limit('temperature', delta_T_max)

####################################################################
###################     Run Simulation     #########################
####################################################################
# set up output data arrays
states = ct.SolutionArray(
    cyl.phase,
    extra=('t', 'ca', 'V', 'm', 'mdot_in', 'mdot_out', 'dWv_dt'),
)

# simulate with a maximum resolution of 1 deg crank angle
dt = 1. / (360 * f)
t_stop = sim_n_revolutions / f
while sim.time < t_stop:

    # perform time integration
    sim.advance(sim.time + dt)

    # calculate results to be stored
    dWv_dt = - (cyl.phase.P - ambient_air.phase.P) * A_piston * \
        piston_speed(sim.time)

    # append output data
    states.append(cyl.phase.state,
                  t=sim.time, ca=crank_angle(sim.time),
                  V=cyl.volume, m=cyl.mass,
                  mdot_in=inlet_valve.mass_flow_rate,
                  mdot_out=outlet_valve.mass_flow_rate,
                  dWv_dt=dWv_dt)

####################################################################
###################     Save Results     ###########################
####################################################################

# Dosya adı ve yolunu ayarlayın
out_fn = os.path.join(os.getcwd(), sonuc)
out_dir = os.path.dirname(out_fn)
os.makedirs(out_dir, exist_ok=True)

# Hazır veri sütunları
df = pd.DataFrame({
    "t_s": states.t,
    "ca_deg": states.ca * 180.0 / np.pi,
    "P_bar": states.P / 1.e5,
    "T_K": states.T,
    "heat_release_rate": states.heat_release_rate,
    "dWv_dt_W": states.dWv_dt,
    "V_l": states.V * 1000.0,         # litre
    "m_kg": states.m,
    "mdot_in_kg_s": states.mdot_in,
    "mdot_out_kg_s": states.mdot_out,
})

# Önemli gaz türleri (varsa)
species = ["co2", "CO", "o2", "c12h26"]
for sp in species:
    try:
        df[f"{sp}_X"] = states(sp).X
        # bazı Cantera/array yapılarında Y attribute varsa ekleyelim
        try:
            df[f"{sp}_Y"] = states(sp).Y
        except Exception:
            # Eğer Y yoksa mole fraksiyondan kabaca tahmin atla
            df[f"{sp}_Y"] = np.nan
    except Exception:
        # Tür yoksa NaN ile doldur
        df[f"{sp}_X"] = np.nan
        df[f"{sp}_Y"] = np.nan

# Türlerin anlık kütle akışı (mdot_out * Y_i) - eğer Y varsa hesapla
df["co_mass_flow_out_kg_s"] = df["mdot_out_kg_s"] * df.get("co_Y", 0)
df["co2_mass_flow_out_kg_s"] = df["mdot_out_kg_s"] * df.get("co2_Y", 0)
df["o2_mass_flow_out_kg_s"] = df["mdot_out_kg_s"] * df.get("o2_Y", 0)

# ppm (mole fraction * 1e6) için
for sp in species:
    df[f"{sp}_ppm"] = df[f"{sp}_X"] * 1e6

# P-V verisi (orijinal grafikte kullanılan filtreyi aynen uygulayabilirsiniz)
pv_mask = df["t_s"] > 0.04
pv_df = df.loc[pv_mask, ["V_l", "P_bar"]].reset_index(drop=True)

# Emisyon zaman serisi için seçilmiş sütunlar
emissions_cols = ["t_s", "mdot_out_kg_s"] + [f"{sp}_X" for sp in species] + [f"{sp}_ppm" for sp in species] + \
                 ["co_mass_flow_out_kg_s", "co2_mass_flow_out_kg_s", "o2_mass_flow_out_kg_s"]
em_df = df.loc[:, [c for c in emissions_cols if c in df.columns]].reset_index(drop=True)

# Özet (önceden hesaplandıysa kullan) — değilse hesaplamaları burada basitçe atla
summary = {}
# Note: Q, W, eta, CO_emission are not defined in the extracted code.
# They might have been calculated in the plotting cell or earlier.
# I will define dummy values or try to calculate them if possible, or just skip.
# The original code had a try-except block.

# heat release
Q = trapezoid(states.heat_release_rate * states.V, states.t)
output_str = '{:45s}{:>4.1f} {}'
print(output_str.format('Heat release rate per cylinder (estimate):',
                        Q / states.t[-1] / 1000., 'kW'))

# expansion power
W = trapezoid(states.dWv_dt, states.t)
print(output_str.format('Expansion power per cylinder (estimate):',
                        W / states.t[-1] / 1000., 'kW'))

# efficiency
eta = W / Q
print(output_str.format('Efficiency (estimate):', eta * 100., '%'))

# CO emissions
MW = states.mean_molecular_weight
CO_emission = trapezoid(MW * states.mdot_out * states('CO').X[:, 0], states.t)
CO_emission /= trapezoid(MW * states.mdot_out, states.t)

try:
    summary["Heat_release_kJ"] = Q / 1000.0
    summary["Expansion_work_kJ"] = W / 1000.0
    summary["Efficiency_percent"] = eta * 100.0
    summary["CO_emission_ppm_estimate"] = CO_emission * 1e6
except Exception:
    # Eğer bu değişkenler mevcut değilse NaN ata
    summary["Heat_release_kJ"] = np.nan
    summary["Expansion_work_kJ"] = np.nan
    summary["Efficiency_percent"] = np.nan
    summary["CO_emission_ppm_estimate"] = np.nan

summary_df = pd.DataFrame.from_dict(summary, orient="index", columns=["value"])

# Excel'e yaz
with pd.ExcelWriter(out_fn, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="time_series_all", index=False)
    pv_df.to_excel(writer, sheet_name="P_vs_V", index=False)
    em_df.to_excel(writer, sheet_name="emissions_time_series", index=False)
    summary_df.to_excel(writer, sheet_name="summary", index=True)

print(f"Sonuçlar kaydedildi: {out_fn}")
