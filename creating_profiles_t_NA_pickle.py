# apply_kooi_chl_to_profiles_t.py
import os, pickle, shutil
import numpy as np

IN = "profiles_t.pickle"
OUT = "profiles_t_NA.pickle"
BACKUP = IN + ".bak"

if not os.path.exists(IN):
    raise FileNotFoundError(IN + " not found in current directory.")

with open(IN, "rb") as f:
    data = pickle.load(f)

# Expect list of length 4 
if not (isinstance(data, list) and len(data) == 4):
    raise RuntimeError("Unexpected structure: expected list of length 4.")

depth = np.asarray(data[0])                    
time_arr = np.asarray(data[1], dtype=float)    
orig_field2 = np.asarray(data[2])                   # (24,75)  <-- ambient algae concentration
orig_field3 = np.asarray(data[3])                   # (24,75)  <-- algae growth rate

nt, nz = orig_field3.shape
print("Detected nt, nz =", nt, nz, "depth len:", depth.size) # should be (24,75)

# ---------- Kooi Table S2 North Atlantic (surface range 2.2-4 mg m^-3) ----------
Chl_zbase_mean = 2.950   # mg m^-3 (table)
# Normalized parameters from Table S2 (2.2-4 col)
Cb = 0.188
s  = 0.0
Cmax = 0.885
Zmax_norm = 0.378 
Delta_z_norm = 1.081
Z_base = 26.1
#Not normalized parameters from Table S2 (2.2-4 col)
Zmax=9.87
Delta_z=29.21

#Light parameters
Im_noon_d = 1.2e8         #muE m^-2 d^-1
Iopt_d = 1.8e13           #muE m^-2 d^-1
day_fraction = 12.0/24.0  # default 12:12h day-night variation 
Im_noon_s=Im_noon_d/43200  #12h of daylight assumed (43200 seconds). #new units muE m^-2 s^-1
Iopt_s=Iopt_d/43200        #muE m^-2 s^-1

# Light extinction: epsilon = epsilon_w + epsilon_p * Chl_a
epsilon_w = 0.2 #water extinction coeff #m^-1
epsilon_p = 0.02 #algae extinction coeff #m^-1 mg^-1 chl L^-1

#---------------------------- Kooi Table S1 ----------------------------
mu_max_d = 1.85 #d^-1 
mu_max_s = 1.85/86400 #86400 seconds per day #s^-1
alpha = 0.12 #d^-1
Tmin = 0.2 #deg celcius
Tmax = 33.3 #deg celcius
Topt = 26.7 #deg celcius
carbon_per_cell_mg = 2726e-9 #mg per carbon cell #median value taken as mentioned in main body of paper


# Seasonal modulation for Chl_zbase(t)
# Interpret the 24 time points as monthly-like samples:
seasonal_amp = 0.5*Chl_zbase_mean     # tune as needed
phase_month = 3.0      # month of peak (March-ish); adjust if desired
# Build month index for nt samples (0..23 -> month fraction)
indices = np.arange(nt)
month_index = indices % 12
Chl_zbase_t = Chl_zbase_mean + seasonal_amp * np.sin(2.0 * np.pi * (month_index - phase_month) / 12.0)
Chl_zbase_t = np.clip(Chl_zbase_t, 0.0, None)

# Kooi eqn 13
def chl_normalized_shape(z, Cb, s, Cmax, Zmax, Delta_z):
    # C_b - s*z  + C_max * exp( - ((z - Zmax)/Delta_z)**2 )
    return Cb - s * z + Cmax * np.exp( - ((z - Zmax) / Delta_z)**2 )

# Build new chl_tz Kooi eqn 13
chl_tz = np.zeros((nt, nz), dtype=float)
for it in range(nt):
    base = Chl_zbase_t[it]
    norm = chl_normalized_shape(depth, Cb, s, Cmax, Zmax, Delta_z)
    chl_tz[it, :] = base * norm #this is also Chl a
# Clip negatives (in case linear background gives negative values at large z)
chl_tz = np.clip(chl_tz, 0.0, None)

#------------------Construct Light Intensity Funciton--------------
dz = np.gradient(depth)
nt,nz=chl_tz.shape
#Build surface light intensity using modified sinuosoidal function
I0 = Im_noon_s * np.maximum(0.0, np.sin(2.0 * np.pi * (time_arr))) #Kooi eqn 20
I0 = np.asarray(I0, dtype=float).reshape(nt)

#Compute epsilon and I 
eps = epsilon_w + epsilon_p * chl_tz #Kooi eqn 21 #shape (nt,nz) # m^-1
# integrate to optical depth tau(t,z) using simple cumulative sum along depth
tau_tz = np.cumsum(eps * dz[None, :], axis=1) #(nt,nz) 
# compute I(z,t) = I0(t) * exp(-tau)
I_z = I0[:, None] * np.exp(-tau_tz) #(nt,nz) #Kooi eqn 19

#Compute mu_opt (light-limited potential growth) 
def muopt(I): #growth rate under optimal temperature conditions
    return mu_max_s*(I/(I+(mu_max_s/alpha)*((I/Iopt_s)-1)**2)) #Kooi eqn 17

#Call in temperature profile from profileNA.pickle
with open('profileNA.pickle', 'rb') as f:
    depth,T_z,S_z,rho_z,upsilon_z,mu_z = pickle.load(f) #tuple

#Compute temperature influence on growth rate
def phi(T): #Kooi eqn 18
    T = np.asarray(T, dtype=float) 
    num = (T - Tmax) * (T - Tmin)**2 
    denom = (Topt - Tmin) * ( (Topt - Tmin) * (T - Topt)
                             - (Topt - Tmax) * (Topt + Tmin - 2.0 * T) )

    phi_out = np.zeros_like(T, dtype=float) #ensuring correct data structure 

    # Phi nonzero only for Tmin < T < Tmax)
    valid = (T > Tmin) & (T < Tmax)

    # avoid division by very small denominators
    safe_denom = denom.copy()
    safe_denom[np.abs(safe_denom) < 1e-12] = np.nan  # will produce nan instead of inf

    # compute where valid
    phi_vals = np.empty_like(T, dtype=float)
    phi_vals[:] = np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        phi_vals[valid] = num[valid] / safe_denom[valid]

    # replace nan/negatives with zero (Kooi's Phi >= 0)
    phi_vals = np.nan_to_num(phi_vals, nan=0.0, posinf=0.0, neginf=0.0)
    phi_vals[phi_vals < 0] = 0.0

    phi_out = phi_vals
    return phi_out

#Defining mu (algae growth) 
mu_opt=muopt(I_z)
phi_z=phi(T_z)
Phi_tz = np.tile(phi_z[None, :], (nt, 1)) 
mu = mu_opt*Phi_tz #Kooi eqn 16
muprime = mu/mu_max_s 
muprime = np.clip(muprime, 0.0, 1.0)
mu_d=mu*86400 #convert from s^-1 to d^-1 

#Compute Chl:C ratio Kooi eqn 12
Tcol_matrix = np.tile(T_z[None, :], (nt, 1))
chl_C_ratio = 0.003 + 1.0154 * np.exp(0.050 * Tcol_matrix) * np.exp(-0.059*I_z/1e6)*muprime

#Convert chlorophyll to carbon 
carbon_mg_m3=chl_tz/chl_C_ratio 

#Convert carbon to cells 
ambient_cells=carbon_mg_m3/carbon_per_cell_mg

#Eutrophic depth. Below this zero ambient cells
for it in range(nt):
    mask_below = depth >= Z_base
    ambient_cells[it, mask_below] = 0.0

# Diagnostics before replacing
print("phi_z min/max:", phi_z.min(), phi_z.max())
print("sample phi_z[:6]:", phi_z[:6])
print("Original field2 min/max:", np.nanmin(orig_field2), np.nanmax(orig_field2))
print("Original field3 min/max:", np.nanmin(orig_field3), np.nanmax(orig_field3))
print ("New field2 min/max:", np.nanmin(ambient_cells), np.nanmax(ambient_cells))
print("New field3 min/max:", np.nanmin(mu), np.nanmax(mu))
print("Chl_zbase_t (sample):", np.round(Chl_zbase_t,3))
print("I0_t [first 6]:", I0[:6])
print("I_z surface->bottom sample (t=0):", I_z[0,0], I_z[0,-1])
print("mu min/mean/max:", np.nanmin(mu), np.nanmean(mu), np.nanmax(mu))
print("ambient_cells min/mean/max:", np.nanmin(ambient_cells), np.nanmean(ambient_cells), np.nanmax(ambient_cells))

# Prepare new list, preserving element 0 & 1, replacing element 2 & 3
new_list = [depth.copy(), time_arr.copy(), ambient_cells, mu_d]

# Backup original and save
shutil.copy(IN, BACKUP)
with open(OUT, "wb") as f:
    pickle.dump(new_list, f)

print(f"Backed up {IN} -> {BACKUP}")
print(f"Wrote new profiles time-dependent file: {OUT}")