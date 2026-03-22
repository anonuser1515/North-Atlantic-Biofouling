# Run where profiles.pickle lives. Produces profileNA.pickle and keeps a backup of original.
import os, shutil, pickle
import numpy as np

IN_PICKLE = "profiles.pickle"
OUT_PICKLE = "profileNA.pickle"
BACKUP = IN_PICKLE + ".bak"

if not os.path.exists(IN_PICKLE):
    raise FileNotFoundError(f"{IN_PICKLE} not found in {os.getcwd()}")

# ----------------------  North Atlantic parameters (Kooi et al. SI) --------------------------------
# Temperature hill params table S4
T_surf = 8.0
T_bot  = 2.0
z_c    = 1200.0   # positive depth magnitude (m)
p_param = 2.0

# Salinity polynomial params table S4
#c1..c6 polynomial coefficients for S(z). 
sal_c = np.array([
    -2.4306209411E-16,  # c1 
    -2.3825929024E-12,  # c2 
    -8.0374560926E-09,  # c3 
    -1.0613797323E-05,  # c4 
    -4.0153966208E-03,  # c5 
     3.4908138893E+01   # c6 
], dtype=float)

z_fix = 1000  # positive magnitude used 
S_fix = 34.5

# ----------------------
# Density coefficients from table S1 
a1 = 9.999e2
a2 = 2.034e-2
a3 = -6.162e-3
a4 = 2.261e-5
a5 = -4.657e-8

bb1 = 8.020e2
bb2 = -2.001
bb3 = 1.677e-2
bb4 = 2.261e-5
bb5 = -4.657e-5

# ----------------------
# Defining functions: temperature, salinity, density, kinematic/dynamic viscosity
def S_of_z(z, c_coeffs, zfix_m, Sfix_gkg=34.5, scale=1, sign=-1.0):
    #salinity polynomial evaluator.
    import numpy as _np

    scalar_in = _np.isscalar(z)
    z_arr = _np.asarray(z, dtype=float)
    z_pos = _np.abs(z_arr)

    # compute x that goes into polynomial
    if scale == 0:
        raise ValueError("scale must be non-zero")
    x = sign * (z_pos / float(scale))

    coeffs = _np.asarray(c_coeffs, dtype=float)  # highest->lowest expected
    S_pol = _np.polyval(coeffs, x)               # c1*x**5 + c2*x**4 + ... + c6

    # apply z_fix (zfix_m is in m, compare using z_pos)
    mask_below = z_pos >= abs(zfix_m)
    if _np.any(mask_below):
        S_pol = S_pol.copy()
        S_pol[mask_below] = float(Sfix_gkg)

    if scalar_in:
        return float(S_pol)
    return S_pol


def T_of_z(z, Tsurf=T_surf, Tbot=T_bot, zc=z_c, p=p_param): # Hill function temperature profile

    #Implements:
        #T(z) = T_surf + (T_bot - T_surf) * ( z**p / ( z**p + zc**p ) )

    
    z = np.asarray(z, dtype=float)
    z_pos = np.abs(z)    # incase of negative depth conventions

    # use elementwise power
    zp = np.power(z_pos, p, dtype=float)
    zc_p = float(zc) ** p

    # compute fraction (denominator is > 0 because zc_p > 0 given)
    frac = zp / (zp + zc_p)

    return Tsurf + (Tbot - Tsurf) * frac


def rho_sw_kooi_exact(T, S): #Sharqawy eqn density profile
    #a1 constant term b1 constant term wrt T
    #Units: T in degC, S in g/kg. Returns kg/m^3.
    
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    rho_pw = a1 + a2*T + a3*T**2 + a4*T**3 + a5*T**4
    rho_s  = bb1*S + bb2*S*T + bb3*S*T**2 + bb4*S*T**3 + bb5*(S**2)*(T**4)
    return rho_pw + rho_s


# Kooi eqn 26
def mu_water(T):
    # pure water dynamic viscosity (Pa s)
    T = np.asarray(T, dtype=float)
    return 4.2844e-5 + 1.0 / (0.156*(T + 64.993)**2 - 91.296)

# Kooi eqn 27
def mu_seawater(T, S):
    # S expected in g/kg 
    T= np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    mu_w = mu_water(T)
    # A(t) and B(t) from Kooi et al. 
    A = 1.541 + 1.998e-2 * T - 9.52e-5 * T**2 
    B = 7.974 - 7.561e-2 * T + 4.724e-4 * T**2
    return mu_w * (1.0 + A * S + B * S**2)

# ----------------------
# Load original pickle (tuple-based) and infer depth vector if present
with open(IN_PICKLE, "rb") as f:
    old = pickle.load(f)

# Determine whether tuple/list and try to find an existing z to preserve sampling
z = None
if isinstance(old, (list, tuple)): # should be a tuple
    # look for a 1-D numeric array with reasonable max (~<=10000m)
    for elem in old:
        try:
            arr = np.asarray(elem)
            if arr.ndim == 1 and arr.size > 1 and arr.max() <= 20000:
                # plausible depth vector if it starts at 0 or small positive
                if abs(arr[0]) <= 10.0:
                    z = arr
                    break
        except Exception:
            continue
elif isinstance(old, dict):
    # if dict try keys
    if "z" in old:
        z = np.asarray(old["z"], dtype=float)


# Compute the Kooi profiles 
Tz = T_of_z(z)
Sz_gkg = S_of_z(z, sal_c, z_fix, S_fix)
Sz_kgkg = Sz_gkg / 1000.0

# Sanity check: ensure Sz reasonable
if np.any(np.isnan(Sz_gkg)) or np.nanmin(Sz_gkg) < 0 or np.nanmax(Sz_gkg) > 100:
    print("Warning: salinity values look suspicious (min,max) ->", np.nanmin(Sz_gkg), np.nanmax(Sz_gkg))

# Compute density and viscosities
rhoz = rho_sw_kooi_exact(Tz, Sz_kgkg) 
mu_sw = mu_seawater(Tz, Sz_kgkg)
nu_z = mu_sw / rhoz


# Prepare output tuple: ordering based off original pickle file should be (z, T, S, rho, nu, mu)
out_tuple = (z, Tz, Sz_gkg, rhoz, nu_z, mu_sw)

# Backup original file (do not overwrite)
shutil.copy(IN_PICKLE, BACKUP)
print(f"Backed up original {IN_PICKLE} -> {BACKUP}")

# Save new file under different name, North Atlantic (NA) specific
with open(OUT_PICKLE, "wb") as f:
    pickle.dump(out_tuple, f)

print("S(0) g/kg:", S_of_z(0, sal_c, z_fix, S_fix))
print("S(10 m) g/kg:", S_of_z(10, sal_c, z_fix, S_fix))
print("S(500 m) g/kg:", S_of_z(500, sal_c, z_fix, S_fix))

print(f"Wrote new North Atlantic profile to {OUT_PICKLE}")
print("Summary (first few values):") #Check values look reasonable
print(" z[:5] =", z[:5])
print(" Tz[:5] =", Tz[:5])
print(" Sz[:5] =", Sz_gkg[:5])
print(" rhoz[:5] =", rhoz[:5])
print(" mu_sw[:5] =", mu_sw[:5])