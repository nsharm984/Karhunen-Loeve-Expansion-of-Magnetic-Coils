import numpy as np
from simsopt.geo import CurveXYZFourier
from simsopt.field import BiotSavart, coils_via_symmetries
from simsopt.configs import get_data

import sys 

def gp_perturbation_analytic(curve, sigma, length_scale, n_terms=None, rng=None):
    rng = np.random.default_rng(rng) 
    t = np.asarray(curve.quadpoints, dtype=float)
    N = len(t) # number of points
    n_terms = n_terms if n_terms is not None else curve.order
    d = t[:, None] - t[None, :]
    k = np.arange(1,n_terms+1) # (n,)
    length_scale = length_scale*2*np.pi # convert to radians

    S_n = sigma**2 * length_scale * 1/np.sqrt(2 * np.pi) * np.exp(-0.5 * (length_scale *k)**2) # (n,)
    c0 = sigma**2 * length_scale * 1/np.sqrt(2 * np.pi) * rng.standard_normal(3) # (3,)
    a = np.sqrt(2*S_n)[:, None] * rng.standard_normal((n_terms, 3))  # (n,3) independent weights per coordinate
    b = np.sqrt(2*S_n)[:, None] * rng.standard_normal((n_terms, 3))  # (n,3) independent weights per coordinate

    def delta(t):
        ang = 2*np.pi*np.multiply.outer(np.asarray(t, float), k) # (N,n)
        return c0 + np.cos(ang) @ a + np.sin(ang) @ b # (N,3)

    return delta(t), (c0, a, b), S_n # returns perturbtions, the KL, and kernel spectral density

def get_curves(model: str, sigma: float = 0.1, length_scale: float = 0.2, n_terms: int = 10, rng_seed: int = 42):
    curves, currents, ma, nfp, _ = get_data(model)
    curves_new = []
    rng_list = np.random.default_rng(rng_seed).integers(0, 1000, size=len(curves))  # generate a list of random seeds for each curve
    
    del_xyz_list = [gp_perturbation_analytic(curve, sigma=sigma, length_scale=length_scale, n_terms=n_terms, rng=rng_list[i])[0] for i, curve in enumerate(curves)]  
    xyz_perts = [xyz + del_xyz for xyz, del_xyz in zip([curve.gamma() for curve in curves], del_xyz_list)]  # new coils with perturbations
    c = [CurveXYZFourier(curve.quadpoints, order=curve.order) for curve in curves] # create new CurveXYZFourier objects for each curve

    for curve, xyz_pert in zip(c, xyz_perts):
        curve.least_squares_fit(xyz_pert)
        curves_new.append(curve)

    bs = BiotSavart(coils_via_symmetries(curves_new, currents, nfp, True))

    return curves_new, currents, ma, nfp, bs 


