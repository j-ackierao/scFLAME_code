# ============================================================
# merge_sim.py
# Post-hoc greedy merging with:
#   - VII covariance (per-cluster diagonal) after merge
#   - Mahalanobis pre-screening to reduce O(K^2) cost
#   - Law of total variance for merged covariance
# ============================================================

import torch, torch.nn as nn, torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import time, os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from sklearn.manifold import TSNE
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
import scanpy as sc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Core utilities
# ============================================================

def log_nb_pmf(x, mu, r, eps=1e-8):
    mu = mu.clamp(min=eps); r = r.clamp(min=eps)
    return (torch.lgamma(x + r) - torch.lgamma(r) - torch.lgamma(x + 1.0)
            + r * (torch.log(r) - torch.log(r + mu))
            + x * (torch.log(mu) - torch.log(r + mu)))

def sample_diag_gaussian(m, log_s, mc=1):
    eps = torch.randn(mc, *m.shape, device=m.device)
    return m.unsqueeze(0) + eps * torch.exp(log_s).unsqueeze(0)

def kl_diag_gaussian_to_std_normal(m, log_s):
    var = torch.exp(2.0 * log_s)
    return 0.5 * torch.sum(var + m * m - 1.0 - 2.0 * log_s, dim=-1)


# ============================================================
# EII GMM
# ============================================================

class EII_GMM:
    def __init__(self, n_components=3, n_init=10, max_iter=100, tol=1e-4, random_state=None):
        self.n_components = n_components
        self.n_init = n_init; self.max_iter = max_iter
        self.tol = tol; self.random_state = random_state
        self.means_ = self.sigma2_ = self.weights_ = self.lower_bound_ = None

    def _initialize_parameters(self, X):
        N, D = X.shape; K = self.n_components
        km = KMeans(n_clusters=K, n_init=10, random_state=self.random_state)
        labels = km.fit_predict(X)
        means = km.cluster_centers_
        weights = np.bincount(labels, minlength=K) / N
        sigma2 = sum(np.sum((X[labels == k] - means[k]) ** 2)
                     for k in range(K) if (labels == k).any())
        return means, max(sigma2 / (N * D), 1e-6), weights

    def _e_step(self, X, means, sigma2, weights):
        N, D = X.shape; K = self.n_components
        log_prob = np.zeros((N, K))
        for k in range(K):
            log_prob[:, k] = (-0.5 * D * np.log(2 * np.pi * sigma2)
                              - np.sum((X - means[k]) ** 2, axis=1) / (2 * sigma2))
        log_prob += np.log(weights + 1e-10)
        log_norm = logsumexp(log_prob, axis=1, keepdims=True)
        return np.exp(log_prob - log_norm), np.sum(log_norm)

    def _m_step(self, X, resp):
        N, D = X.shape; K = self.n_components
        N_k = resp.sum(axis=0); weights = N_k / N
        means = np.array([(resp[:, k:k+1] * X).sum(0) / N_k[k] for k in range(K)])
        sigma2 = sum(np.sum(resp[:, k] * np.sum((X - means[k]) ** 2, axis=1))
                     for k in range(K))
        return means, max(sigma2 / (N * D), 1e-6), weights

    def fit(self, X):
        if not isinstance(X, np.ndarray): X = np.array(X)
        best_ll, best_params = -np.inf, None
        for i in range(self.n_init):
            seed = (self.random_state + i) if self.random_state is not None else None
            np.random.seed(seed)
            means, sigma2, weights = self._initialize_parameters(X)
            ll = -np.inf
            for _ in range(self.max_iter):
                resp, new_ll = self._e_step(X, means, sigma2, weights)
                if abs(new_ll - ll) < self.tol: break
                ll = new_ll
                means, sigma2, weights = self._m_step(X, resp)
            if ll > best_ll:
                best_ll, best_params = ll, (means, sigma2, weights)
        self.means_, self.sigma2_, self.weights_ = best_params
        self.lower_bound_ = best_ll
        self.covariances_ = np.full(self.n_components, self.sigma2_)
        return self

    def predict_proba(self, X):
        if not isinstance(X, np.ndarray): X = np.array(X)
        resp, _ = self._e_step(X, self.means_, self.sigma2_, self.weights_)
        return resp

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

def train_nb_fa(X, C=None, batch=None, q=10, mc_samples=5, epochs=300, lr=1e-2, disp=None, batch_size=8192, verbose=True):
    N, D = X.shape
    if C is None:
        C = torch.ones(N, device=device)
    else:
        if isinstance(C, np.ndarray): C = torch.from_numpy(C)
        C = C.to(device)

    if batch is None:
        batch_idx = torch.zeros(N, dtype=torch.long, device=device)
        E = 1
    else:
        if isinstance(batch, np.ndarray): batch = torch.from_numpy(batch)
        batch_idx = batch.to(device).long()
        E = int(batch_idx.max().item()) + 1

    L     = torch.nn.Parameter(torch.randn(D, q, device=device) * 0.1)
    alpha = torch.nn.Parameter(torch.zeros(D, device=device))
    delta_free = torch.nn.Parameter(torch.zeros(max(E - 1, 0), D, device=device))

    if disp is None:
        log_phi = torch.nn.Parameter(torch.log(torch.ones(D, device=device) * 5.0))
    else:
        if isinstance(disp, np.ndarray): disp = torch.from_numpy(disp)
        elif isinstance(disp, (float, int)): disp = torch.full((D,), float(disp))
        log_phi = torch.log(disp.float()).to(device)

    m     = torch.nn.Parameter(torch.randn(N, q, device=device) * 0.1)
    log_s = torch.nn.Parameter(torch.full((N, q), -1.0, device=device))

    opt_global = torch.optim.Adam(([L, alpha, log_phi, delta_free] if disp is None else [L, alpha, delta_free]), lr=lr)
    opt_local  = torch.optim.Adam([m, log_s], lr=lr * 2)

    trace = []; t0 = time.time()
    for ep in range(epochs):
        permutation = torch.randperm(N)
        epoch_loss = 0.0
        
        # Zero gradients at the start of the epoch for full accumulation
        opt_global.zero_grad()
        opt_local.zero_grad()
        
        for i in range(0, N, batch_size):
            batch_indices = permutation[i:i+batch_size] # Refers to mini-batch not biological batch
            B = len(batch_indices) # Track actual batch size for the last remainder chunk
            
            X_batch = X[batch_indices]
            C_batch = C[batch_indices]
            m_batch = m[batch_indices]
            log_s_batch = log_s[batch_indices]
            batch_idx_batch = batch_idx[batch_indices]
        
            # Convert free batch effects into full batch-effect matrix
            # Assumes batch_idx contains values 0, 1, ..., n_batches-1
            delta_full = torch.cat(
                [torch.zeros(1, D, device=device), delta_free],
                dim=0
            )
            delta_batch = delta_full[batch_idx_batch]
            
            mc_z = sample_diag_gaussian(m_batch, log_s_batch, mc=mc_samples)
            
            total_ll = torch.zeros(mc_samples, B, device=device)
            for s in range(mc_samples):
                # Matrix shapes align cleanly now: (B, q) @ (q, D) -> (B, D)
                logmu = alpha.unsqueeze(0) + mc_z[s] @ L.t() + delta_batch + torch.log(C_batch).unsqueeze(1)
                mu  = torch.exp(logmu).clamp(min=1e-8)
                phi = torch.exp(log_phi).unsqueeze(0).clamp(min=0.1, max=100)
                total_ll[s] = log_nb_pmf(X_batch.float(), mu, phi).sum(dim=1)

            batch_elbo = torch.sum(total_ll.mean(0) - kl_diag_gaussian_to_std_normal(m_batch, log_s_batch))
            
            # Scale objective down by full dataset size (N) so accumulated gradients 
            # perfectly match the magnitude of a full-batch step.
            scaled_loss = -batch_elbo / N
            scaled_loss.backward()
            
            epoch_loss += batch_elbo.item()

        # Step updates once per epoch after all chunks have contributed
        params = [L, alpha, log_phi, m, log_s, delta_free] if disp is None else [L, alpha, m, log_s, delta_free]
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        opt_global.step()
        opt_local.step()
        
        # Track the true integrated ELBO metric across the full epoch
        trace.append(epoch_loss)
        
        if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            print(f"Epoch {ep:4d} | Total ELBO {epoch_loss:.1f} | ELBO/N {epoch_loss/N:.4f} | delta {delta_free}")
            
    print(f"NBFA training time: {time.time() - t0:.2f}s")
    return dict(L=L, alpha=alpha, log_phi=log_phi, m=m, log_s=log_s, trace=trace, C=C, delta_free=delta_free, batch_idx=batch_idx, B=E)

# ============================================================
# NBMCFA (VRAM-Optimized for 68k)
# ============================================================

def m_step_alpha(r, alpha_0):
    return alpha_0 + r.sum(dim=0)

def compute_elbo_nbmcfa(X, L, gamma, log_phi, A, m, log_s, r, nu_k, omega2_k,
                         alpha, alpha_0, batch_idx, delta_free, mc_samples=5, batch_size=8192):
    """Chunked ELBO calculation to prevent out-of-memory errors."""
    N, D = X.shape; K = len(alpha); s = torch.exp(log_s)
    E_log_pi = torch.digamma(alpha) - torch.digamma(alpha.sum())

    if batch_idx is None or delta_free is None:
        delta_i = torch.zeros(N, D, device=X.device)
        E_log_p_delta = torch.tensor(0.0, device=X.device)
    else:
        delta_full = torch.cat([torch.zeros(1, D, device=X.device), delta_free], dim=0)
        delta_i = delta_full[batch_idx]
        E_log_p_delta = -0.5 * torch.sum(delta_free ** 2) / 1.0
    
    # 1. Chunked reconstruction log-likelihood calculation
    E_log_p_y = 0.0
    with torch.no_grad():
        for i in range(0, N, batch_size):
            idx = slice(i, i + batch_size)
            X_b, A_b, m_b, ls_b = X[idx], A[idx], m[idx], log_s[idx]
            delta_b = delta_i[idx]
            
            mc_z = sample_diag_gaussian(m_b, ls_b, mc=mc_samples)
            Lz = torch.einsum('snq,dq->snd', mc_z, L)
            
            log_lik_b = torch.zeros(mc_samples, X_b.shape[0], device=X.device)
            for s_idx in range(mc_samples):
                logmu = gamma.unsqueeze(0) + Lz[s_idx] + delta_b + torch.log(A_b).unsqueeze(1)
                mu  = torch.exp(logmu).clamp(min=1e-8)
                phi = torch.exp(log_phi).unsqueeze(0).clamp(min=0.1, max=100)
                log_lik_b[s_idx] = log_nb_pmf(X_b.float(), mu, phi).sum(dim=1)
            E_log_p_y += log_lik_b.mean(0).sum().item()

    # 2. Global structural terms (safe to compute full-batch as they don't involve D=5000)
    E_log_p_z_given_c = torch.tensor(0.0, device=X.device)
    for k in range(K):
        diff_sq = (m - nu_k[k].unsqueeze(0)) ** 2
        log_p_z_k = -0.5 * torch.sum(
            torch.log(2 * torch.pi * omega2_k[k]) + (diff_sq + s**2) / omega2_k[k], dim=1)
        E_log_p_z_given_c += torch.sum(r[:, k] * log_p_z_k)
        
    E_log_p_c = torch.sum(r * E_log_pi.unsqueeze(0))
    log_B_alpha_0 = torch.lgamma(alpha_0).sum() - torch.lgamma(alpha_0.sum())
    E_log_p_pi = -log_B_alpha_0 + torch.sum((alpha_0 - 1.0) * E_log_pi)
    H_q_z = 0.5 * torch.sum(1 + np.log(2 * np.pi) + 2 * log_s)
    H_q_c = -torch.sum(r * torch.log(r + 1e-10))
    log_B_alpha = torch.lgamma(alpha).sum() - torch.lgamma(alpha.sum())
    neg_H_q_pi = -log_B_alpha + torch.sum((alpha - 1.0) * E_log_pi)
    
    return E_log_p_y + E_log_p_z_given_c + E_log_p_c + E_log_p_pi + E_log_p_delta + H_q_z + H_q_c - neg_H_q_pi

def e_step_responsibilities_nbmcfa(m, s, nu_k, omega2_k, alpha, temperature=1.0):
    N, q = m.shape; K = len(alpha)
    E_log_pi = torch.digamma(alpha) - torch.digamma(alpha.sum())
    log_r = torch.zeros(N, K, device=m.device)
    for k in range(K):
        diff_sq = (m - nu_k[k].unsqueeze(0)) ** 2
        log_p_z_k = -0.5 * torch.sum(
            torch.log(2 * torch.pi * omega2_k[k]) + (diff_sq + s**2) / omega2_k[k], dim=1)
        log_r[:, k] = (E_log_pi[k] + log_p_z_k) / temperature
    return torch.exp(log_r - torch.logsumexp(log_r, dim=1, keepdim=True))

def e_step_latent_nbmcfa(X, L, gamma, log_phi, A, m, log_s, r, nu_k, omega2_k,
                          batch_idx=None, delta_free=None, mc_samples=5, lr=1e-2, steps=10, batch_size=8192):
    """Optimizes local cell coordinates independently using step-wise data chunks."""
    N, D = X.shape; K = r.shape[1]

    L = L.detach()
    log_phi = log_phi.detach()
    delta_free = delta_free.detach() if delta_free is not None else None
    
    # Initialize output matrices
    m_out = m.clone()
    ls_out = log_s.clone()

    if batch_idx is None or delta_free is None:
        delta_i = torch.zeros(N, D, device=X.device)
    else:
        delta_full = torch.cat([torch.zeros(1, D, device=X.device), delta_free], dim=0)
    
    # Loop over blocks of cells to isolate the active gradient graph
    for i in range(0, N, batch_size):
        idx = slice(i, i + batch_size)
        B = m[idx].shape[0]
        
        # Isolate local slice tensors
        X_b, A_b, r_b = X[idx], A[idx], r[idx]
        delta_b = delta_full[batch_idx[idx]] if delta_full is not None else torch.zeros(B, D, device=X.device)
        m_p = m[idx].detach().clone().requires_grad_(True)
        ls_p = log_s[idx].detach().clone().requires_grad_(True)
        
        opt = torch.optim.Adam([m_p, ls_p], lr=lr)
        
        for _ in range(steps):
            opt.zero_grad()
            s_p = torch.exp(ls_p)
            mc_z = sample_diag_gaussian(m_p, ls_p, mc=mc_samples)
            Lz = torch.einsum('snq,dq->snd', mc_z, L)
            
            log_lik = torch.zeros(mc_samples, B, device=X.device)
            for s_idx in range(mc_samples):
                logmu = gamma.unsqueeze(0) + Lz[s_idx] + delta_b + torch.log(A_b).unsqueeze(1)
                mu  = torch.exp(logmu).clamp(min=1e-8)
                phi = torch.exp(log_phi).unsqueeze(0).clamp(min=0.1, max=100)
                log_lik[s_idx] = log_nb_pmf(X_b.float(), mu, phi).sum(dim=1)
            
            E_log_p_y = log_lik.mean(0)
            E_log_p_z = torch.zeros(B, device=X.device)
            for k in range(K):
                diff_sq = (m_p - nu_k[k].unsqueeze(0)) ** 2
                log_p_z_k = -0.5 * torch.sum(
                    torch.log(2 * torch.pi * omega2_k[k]) + (diff_sq + s_p**2) / omega2_k[k], dim=1)
                E_log_p_z += r_b[:, k] * log_p_z_k
                
            H_q_z = 0.5 * torch.sum(1 + np.log(2 * np.pi) + 2 * ls_p, dim=1)
            (-torch.sum(E_log_p_y + E_log_p_z + H_q_z)).backward()
            torch.nn.utils.clip_grad_norm_([m_p, ls_p], max_norm=5.0)
            opt.step()
            
        # Write optimized values back to container
        m_out[idx] = m_p.detach()
        ls_out[idx] = ls_p.detach()
        
    return m_out, ls_out

def m_step_cluster_params(m, s, r):
    N, q = m.shape; K = r.shape[1]
    N_k = r.sum(dim=0); pi_k = N_k / N
    nu_k = torch.zeros(K, q, device=m.device)
    for k in range(K):
        nu_k[k] = (r[:, k:k+1] * m).sum(0) / N_k[k]
    omega2_shared = torch.zeros(q, device=m.device)
    for k in range(K):
        diff_sq = (m - nu_k[k].unsqueeze(0)) ** 2
        omega2_shared += (r[:, k:k+1] * (diff_sq + s**2)).sum(0)
    return nu_k, (omega2_shared / N).clamp(min=1e-6).unsqueeze(0).repeat(K, 1), pi_k

def train_nbmcfa(X, nbfa_result, gmm_result, K, alpha_prior=0.1,
                  epochs=200, mc_samples=5,
                  lr_latent=1e-3, latent_steps=3,
                  lr_L=1e-3, L_steps=1, L_reg=0.0,
                  temp_annealing=True, temp_warmup=None,
                  max_temp=2.0, batch_size=8192, verbose=False):
    N, D = X.shape
    device = X.device
    
    # 1. Initialize Parameters
    L       = torch.nn.Parameter(nbfa_result['L'].detach().clone())
    L_init  = nbfa_result['L'].detach().clone()
    gamma   = nbfa_result['alpha'].detach().clone()
    delta_free = torch.nn.Parameter(nbfa_result['delta_free'].detach().clone())
    log_phi = torch.nn.Parameter(nbfa_result['log_phi'].detach().clone())
    
    q = L.shape[1]
    A = nbfa_result['C'].detach().clone() if 'C' in nbfa_result else torch.ones(N, device=device)
    m     = nbfa_result['m'].detach().clone()
    log_s = nbfa_result['log_s'].detach().clone()

    batch_idx = nbfa_result['batch_idx']
    E = nbfa_result['B']

    # --- Annealing Schedule ---
    if temp_annealing:
        if temp_warmup is None: temp_warmup = epochs // 3
        temp_schedule = np.concatenate([
            np.linspace(max_temp, 1.0, temp_warmup), 
            np.ones(epochs - temp_warmup)
        ])
    else:
        temp_schedule = np.ones(epochs)

    # --- Cluster Init ---
    if isinstance(alpha_prior, (int, float)):
        alpha_0 = torch.full((K,), float(alpha_prior), device=device)
    else:
        alpha_0 = torch.as_tensor(alpha_prior, device=device, dtype=torch.float32)
    alpha = alpha_0.clone()

    # Load initial GMM params
    if hasattr(gmm_result, "means_"):
        nu_k    = torch.tensor(gmm_result.means_,   dtype=torch.float32, device=device)
        omega2_k = torch.full((K, q), gmm_result.sigma2_, dtype=torch.float32, device=device)
        pi_k    = torch.tensor(gmm_result.weights_, dtype=torch.float32, device=device)
        r       = torch.tensor(gmm_result.predict_proba(m.cpu().numpy()),
                               dtype=torch.float32, device=device)
    else:
        nu_k    = torch.tensor(gmm_result['nu_k'],    dtype=torch.float32, device=device)
        omega2_k = torch.tensor(gmm_result['omega2_k'], dtype=torch.float32, device=device)
        pi_k    = torch.tensor(gmm_result['pi_k'],    dtype=torch.float32, device=device)
        r       = torch.tensor(gmm_result['r'],        dtype=torch.float32, device=device)

    opt_main = torch.optim.Adam([L, log_phi, delta_free], lr=lr_L) 

    trace = {'elbo': [], 'phi_mean': []}
    t0 = time.time()

    # --- STAGE 1: JOINT TRAINING ---
    for ep in range(epochs):
        temp = temp_schedule[ep]
        
        # E-Step: Latents (Chunked inside function) and Responsibilities
        m, log_s = e_step_latent_nbmcfa(X, L, gamma, log_phi, A, m, log_s, r, nu_k, omega2_k,
                                        batch_idx=batch_idx, delta_free=delta_free, mc_samples=mc_samples, lr=lr_latent, steps=latent_steps, batch_size=batch_size)
        s = torch.exp(log_s)
        r = e_step_responsibilities_nbmcfa(m, s, nu_k, omega2_k, alpha, temperature=temp)
        
        # M-Step: Cluster Params
        nu_k, omega2_k, pi_k = m_step_cluster_params(m, s, r)
        alpha = m_step_alpha(r, alpha_0)

        # M-Step: Loadings and Phi (Chunked Gradient Accumulation)
        opt_main.zero_grad()
        
        # Generate random permutation per epoch for stable batch statistics
        permutation = torch.randperm(N)

        delta_full = torch.cat([torch.zeros(1, D, device=device), delta_free], dim=0)

        for i in range(0, N, batch_size):
            batch_indices = permutation[i:i+batch_size]
            
            X_b = X[batch_indices]
            A_b = A[batch_indices]
            m_b = m[batch_indices].detach()
            ls_b = log_s[batch_indices].detach()

            delta_b = delta_full[batch_idx[batch_indices]]
            
            mc_z = sample_diag_gaussian(m_b, ls_b, mc=mc_samples)
            Lz = torch.einsum('snq,dq->snd', mc_z, L)
            
            total_recon_b = 0
            for si in range(mc_samples):
                mu = torch.exp(gamma.unsqueeze(0) + Lz[si] + delta_b + torch.log(A_b).unsqueeze(1)).clamp(min=1e-8)
                phi = torch.exp(log_phi).unsqueeze(0).clamp(min=0.05, max=100.0)
                total_recon_b += log_nb_pmf(X_b.float(), mu, phi).sum()
            
            # Scale chunk loss by N so accumulated steps match standard magnitudes
            chunk_loss = -(total_recon_b / mc_samples) / N
            chunk_loss.backward()

        # Apply regularization penalty outside the loop for the final step update

        sigma_delta2 = 1.0

        delta_penalty = (
            torch.sum(delta_free ** 2) / (2 * sigma_delta2)
        )

        # Loading regularisation
        L_penalty = L_reg * torch.sum((L - L_init) ** 2)

        # Backpropagate the penalties
        (delta_penalty + L_penalty).backward()

        torch.nn.utils.clip_grad_norm_([L, log_phi, delta_free], max_norm=5.0)
        opt_main.step()

        # Tracking (Safe, completely non-grad)
        with torch.no_grad():
            cur_elbo = compute_elbo_nbmcfa(X, L, gamma, log_phi, A, m, log_s, r, nu_k, omega2_k, alpha, alpha_0, batch_idx=batch_idx, delta_free=delta_free, batch_size=batch_size)
            trace['elbo'].append(cur_elbo)
            trace['phi_mean'].append(torch.exp(log_phi).mean().item())

        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"  Ep {ep:3d} | ELBO: {trace['elbo'][-1]:.2f} | Avg Phi: {trace['phi_mean'][-1]:.3f} | delta {delta_free}")

    return {'r': r, 'm': m, 'log_s': log_s, 'nu_k': nu_k, 'L': L.detach(), 
            'log_phi': log_phi.detach(), 'trace': trace, 'gamma': gamma, 'A': A,
            'alpha': alpha, 'pi_k': pi_k, 'delta': torch.cat([torch.zeros(1, D, device=device), delta_free]),
            'batch_idx': batch_idx}



# ============================================================
# Pre-screening: Mahalanobis distance between cluster means
# ============================================================

def mahalanobis_between_clusters(nu_j, nu_k, omega2_j, omega2_k, pi_j, pi_k):
    """
    Mahalanobis distance between cluster means nu_j and nu_k,
    using the responsibility-weighted average covariance as the
    metric — consistent with Hennig (2010).
    """
    pi_m      = pi_j + pi_k
    omega2_avg = (pi_j * omega2_j + pi_k * omega2_k) / pi_m
    diff       = nu_j - nu_k
    return (diff ** 2 / omega2_avg.clamp(min=1e-8)).sum().item()


def get_merge_candidates(nu_k, omega2_k, pi_k, top_m=None):
    """
    Compute Mahalanobis distances for all O(K^2) pairs,
    return pairs sorted by ascending distance (closest first).
    Optionally restrict to top_m candidates.

    top_m=None → evaluate all pairs (safe for small K)
    top_m=K    → evaluate only K cheapest pairs (recommended for large K)
    """
    K = nu_k.shape[0]
    distances = []
    for j in range(K):
        for kk in range(j + 1, K):
            d = mahalanobis_between_clusters(
                nu_k[j], nu_k[kk],
                omega2_k[j], omega2_k[kk],
                pi_k[j], pi_k[kk])
            distances.append((d, j, kk))

    distances.sort(key=lambda x: x[0])   # ascending: closest pairs first

    if top_m is not None:
        distances = distances[:top_m]

    return distances   # list of (distance, j, kk)

def bhattacharyya_distance(nu_i, Sigma_i, nu_j, Sigma_j):
    """
    Bhattacharyya distance between two Gaussians.
    """
    Sigma = 0.5 * (Sigma_i + Sigma_j)

    # Cholesky for stability
    L = torch.linalg.cholesky(Sigma)
    diff = nu_i - nu_j

    # Mahalanobis term
    sol = torch.cholesky_solve(diff.unsqueeze(1), L)
    term1 = 0.125 * (diff.unsqueeze(0) @ sol).squeeze()

    # Log-det term
    logdet_Sigma = 2 * torch.log(torch.diagonal(L)).sum()
    logdet_i = torch.logdet(Sigma_i)
    logdet_j = torch.logdet(Sigma_j)

    term2 = 0.5 * (logdet_Sigma - 0.5 * (logdet_i + logdet_j))

    return (term1 + term2).item()

def compute_bhattacharyya_matrix(nu_k, Sigma_k):
    K = nu_k.shape[0]
    D = torch.zeros(K, K, device=nu_k.device)

    for i in range(K):
        for j in range(i+1, K):
            d = bhattacharyya_distance(
                nu_k[i], Sigma_k[i],
                nu_k[j], Sigma_k[j]
            )
            D[i, j] = D[j, i] = d

    return D

from sklearn.metrics import adjusted_rand_score

# ============================================================
# Merge proposal: law of total variance, VII covariance
# ============================================================

def propose_merge_full(r, m, s, nu_k, pi_k, Sigma_k, j, kk):
    K           = pi_k.shape[0]
    r_new       = r.clone()
    r_new[:, j] = r[:, j] + r[:, kk]
    keep        = [i for i in range(K) if i != kk]
    r_new       = r_new[:, keep]

    nu_new, Sigma_new, pi_new = m_step_cluster_params_full(m, s, r_new)
    return r_new, nu_new, pi_new, Sigma_new


# ============================================================
# New steps with non-diagonal covariances
# ============================================================

def mvn_log_prob(m, s, nu_k, Sigma_k):
    """
    E_q(z)[log p(z | c=k)] for full covariance Sigma_k.
    Accounts for posterior variance via the trace term.
    m:       (N, q)
    s:       (N, q)  posterior std
    nu_k:    (q,)
    Sigma_k: (q, q)
    """
    q = m.shape[1]
    L_chol = torch.linalg.cholesky(Sigma_k)                      # (q, q)
    diff   = m - nu_k.unsqueeze(0)                                # (N, q)

    # Mahalanobis: diff^T Sigma^{-1} diff  via cholesky solve
    v = torch.linalg.solve_triangular(L_chol, diff.T, upper=False).T  # (N, q)
    mahal = (v ** 2).sum(dim=1)                                   # (N,)

    # Trace term: E_q[z^T Sigma^{-1} z] needs tr(Sigma^{-1} diag(s^2))
    Sigma_inv = torch.cholesky_inverse(L_chol)                    # (q, q)
    trace_term = (Sigma_inv.diag() * s**2).sum(dim=1)             # (N,)

    log_det = 2.0 * L_chol.diagonal().log().sum()
    log_p   = -0.5 * (q * np.log(2 * np.pi) + log_det + mahal + trace_term)
    return log_p                                                   # (N,)


def compute_elbo_nbmcfa_full(X, m, log_s, r, nu_k, Sigma_k, pi_k):
    N, D = X.shape; K = len(pi_k); s = torch.exp(log_s)

    E_log_p_z = torch.tensor(0.0, device=X.device)
    for k in range(K):
        E_log_p_z += (r[:, k] * mvn_log_prob(m, s, nu_k[k], Sigma_k[k])).sum()

    E_log_p_c = torch.sum(r * torch.log(pi_k + 1e-10).unsqueeze(0))
    H_q_c     = -torch.sum(r * torch.log(r + 1e-10))

    return E_log_p_z + E_log_p_c + H_q_c


from torch.special import digamma

def e_step_responsibilities_full(m, s, nu_k, Sigma_k, pi_k, r, temperature=1.0,
                                  alpha_0=0.1):
    N, K = m.shape[0], len(pi_k)
    log_r = torch.zeros(N, K, device=m.device)

    # Dirichlet posterior parameters
    N_k      = r.sum(dim=0)                       # effective counts from pi_k
    alpha_k  = alpha_0 + N_k                     # posterior concentration
    alpha_sum = alpha_k.sum()

    # E[log pi_k] under Dirichlet posterior
    E_log_pi = digamma(alpha_k) - digamma(alpha_sum)   # (K,)

    for k in range(K):
        log_r[:, k] = (E_log_pi[k] +
                       mvn_log_prob(m, s, nu_k[k], Sigma_k[k])) / temperature

    return torch.exp(log_r - torch.logsumexp(log_r, dim=1, keepdim=True))

def m_step_cluster_params_full(m, s, r, min_n_k=1.0):
    N, q = m.shape; K = r.shape[1]
    N_k  = r.sum(dim=0).clamp(min=min_n_k)  # prevent div by zero
    pi_k = N_k / N_k.sum()                  # renormalise after clamp

    nu_k    = torch.zeros(K, q,    device=m.device)
    Sigma_k = torch.zeros(K, q, q, device=m.device)

    for k in range(K):
        nu_k[k] = (r[:, k:k+1] * m).sum(0) / N_k[k]

    for k in range(K):
        diff    = m - nu_k[k].unsqueeze(0)
        outer   = torch.einsum('n,ni,nj->ij', r[:, k], diff, diff)
        s_sq    = (r[:, k:k+1] * s**2).sum(0)
        Sigma_k[k] = (outer + torch.diag(s_sq)) / N_k[k]
        Sigma_k[k] += 1e-4 * torch.eye(q, device=m.device)

    return nu_k, Sigma_k, pi_k

# ============================================================
# BIC / ICL for NBMCFA with full covariance
# ============================================================

def count_parameters_nbmcfa(K, q):
    """
    Free parameters in the GMM over latent space:
      - K cluster means (nu_k): K * q
      - K full covariance matrices (Sigma_k): K * q*(q+1)/2
      - mixture weights (pi_k):  K - 1
    NOTE: We deliberately exclude NBFA parameters (L, alpha, phi)
    since those are fixed during merging — only the clustering
    parameters change, so only they should enter the penalty.
    """
    means_params = K * q
    cov_params   = K * q * (q + 1) // 2
    weight_params = K - 1
    return means_params + cov_params + weight_params


def expected_complete_log_likelihood(m, log_s, r, nu_k, Sigma_k, pi_k, alpha_0=0.1):
    s = torch.exp(log_s)
    K = len(pi_k)

    E_log_p_z = torch.tensor(0.0, device=m.device)
    for k in range(K):
        E_log_p_z += (r[:, k] * mvn_log_prob(m, s, nu_k[k], Sigma_k[k])).sum()

    E_log_p_c = torch.sum(r * torch.log(pi_k.clamp(min=1e-10)).unsqueeze(0))

    # Dirichlet prior: penalises small pi_k when alpha_0 < 1
    log_prior = (alpha_0 - 1.0) * torch.log(pi_k.clamp(min=1e-10)).sum()

    return (E_log_p_z + E_log_p_c + log_prior).item()


def assignment_entropy(r):
    """H(q(c)) = -sum_i sum_k r_ik log r_ik  (always >= 0)"""
    return -torch.sum(r * torch.log(r.clamp(min=1e-10))).item()


def compute_bic_icl(m, log_s, r, nu_k, Sigma_k, pi_k, N):
    """
    Returns (BIC, ICL) — higher is better (we want to MAXIMISE these).

    BIC = 2 * Q(theta) - p * log(N)
    ICL = BIC - 2 * H(r)          [entropy term penalises fuzzy assignments]
    
    Both use the complete-data expected log-likelihood Q(theta),
    which is the standard for mixture models and matches what your
    EM is optimising anyway.
    """
    K = len(pi_k)
    q = m.shape[1]
    p = count_parameters_nbmcfa(K, q)

    Q    = expected_complete_log_likelihood(m, log_s, r, nu_k, Sigma_k, pi_k)
    H    = assignment_entropy(r)
    bic  = 2.0 * Q - p * np.log(N)
    icl  = bic - 2.0 * H          # ICL <= BIC; entropy term is non-negative

    return bic, icl

def compute_cluster_coherence(m, s, r, nu_k, Sigma_k, pi_k):
    """
    Between-cluster scatter / within-cluster scatter,
    using the model's shared covariance as the metric.
    Accounts for posterior uncertainty via s_i^2.
    """
    N, q  = m.shape
    K     = len(pi_k)
    s_sq  = torch.exp(2 * s) if s.shape == m.shape else s**2

    # Global mean
    nu_bar = (pi_k.unsqueeze(1) * nu_k).sum(0)   # (q,)

    # Between-cluster scatter: weighted sum of squared distances of 
    # cluster means from global mean
    B = torch.zeros(1, device=m.device)
    for k in range(K):
        diff = nu_k[k] - nu_bar                   # (q,)
        B   += pi_k[k] * (diff ** 2).sum()

    # Within-cluster scatter: responsibility-weighted posterior variance
    # including uncertainty term s_i^2
    W = torch.zeros(1, device=m.device)
    for k in range(K):
        diff_sq = (m - nu_k[k].unsqueeze(0)) ** 2  # (N, q)
        W += (r[:, k:k+1] * (diff_sq + s_sq)).sum()

    # Normalise like Calinski-Harabasz
    if K == 1:
        return 0.0
    score = (B / (K - 1)) / (W / (N - K) + 1e-10)
    return score.item()

def compute_dbi(m, s, r, nu_k):
    """
    Davies–Bouldin index for soft clustering with uncertainty.
    Lower is better.
    """
    N, q = m.shape
    K    = nu_k.shape[0]
    s_sq = torch.exp(2 * s) if s.shape == m.shape else s**2

    # Effective cluster sizes
    N_k = r.sum(dim=0) + 1e-8

    # --- Within-cluster scatter S_i ---
    S = torch.zeros(K, device=m.device)
    for k in range(K):
        diff_sq = (m - nu_k[k].unsqueeze(0))**2
        dist_sq = diff_sq + s_sq
        S[k] = torch.sqrt((r[:, k:k+1] * dist_sq).sum() / N_k[k])

    # --- Between-cluster distances ---
    M = torch.cdist(nu_k, nu_k, p=2) + 1e-8

    # --- DBI ---
    dbi = 0.0
    for i in range(K):
        ratios = []
        for j in range(K):
            if i == j:
                continue
            ratios.append((S[i] + S[j]) / M[i, j])
        dbi += torch.max(torch.stack(ratios))

    return (dbi / K).item()

# ============================================================
# Short re-optimisation after a proposed merge
# ============================================================

def greedy_merge_full(
    X,
    nbfa_result,
    initial_result,
    mc_samples=5,
    top_m=None,
    verbose=True,
    c_true=None,
    K_true=None,
    criterion='icl',
    K_final=2          # ← new: stop when K reaches this value
):
    """
    Greedy merge procedure selecting the best pair according to a chosen criterion.

    criterion:
        - 'bhattacharyya' : merge closest components (min distance)
        - 'bic', 'icl', 'elbo', 'ch', 'dbi', 'silhouette' : maximize score after merge
    """

    current = {k: v for k, v in initial_result.items()}
    K = current['pi_k'].shape[0]

    def compute_scores(result):
        r = result['r']
        m = result['m']
        log_s = result['log_s']
        nu_k = result['nu_k']
        Sigma_k = result['Sigma_k']
        pi_k = result['pi_k']

        bic, icl = compute_bic_icl(m, log_s, r, nu_k, Sigma_k, pi_k, X.shape[0])

        elbo = compute_elbo_nbmcfa_full(X, m, log_s, r, nu_k, Sigma_k, pi_k).item()

        dbi = compute_dbi(m, torch.exp(log_s), r, nu_k)

        return {
            'bic': bic,
            'icl': icl,
            'elbo': elbo,
            'dbi': dbi,
        }

    def score_value(scores):
        """Return scalar objective depending on criterion."""
        return scores[criterion]

    def is_distance_based():
        return criterion == 'bhattacharyya'

    # --- initial scoring ---
    current_scores = compute_scores(current)
    current['final_elbo'] = current_scores['elbo']

    initial_ari = (
        adjusted_rand_score(
            c_true,
            current['r'].argmax(dim=1).cpu().numpy()
        ) if c_true is not None else None
    )

    history = [{
        'K': K,
        'merged_pair': None,
        'delta_criterion': 0.0,
        'ari': initial_ari,
        'nmi': normalized_mutual_info_score(c_true, current['r'].argmax(dim=1).cpu().numpy()) if c_true is not None else None,
        'acc': clustering_accuracy(c_true, current['r'].argmax(dim=1).cpu().numpy()) if c_true is not None else None,
        'bad_merge': False,
        **{f'{s}_score': current_scores[s] for s in current_scores}
    }]

    allocations = {
        K: current['r'].argmax(dim=1).cpu().numpy().copy()
    }

    if verbose:
        if is_distance_based():
            print(f"Start | K={K} | {criterion.upper()} (distance-based)")
        else:
            print(f"Start | K={K} | {criterion.upper()}={current_scores[criterion]:.4f}")

    # ============================================================
    # Main loop
    # ============================================================
    while K > K_final:

        omega2_diag = torch.stack([
            current['Sigma_k'][k].diagonal() for k in range(K)
        ])

        candidates = get_merge_candidates(
            current['nu_k'],
            omega2_diag,
            current['pi_k'],
            top_m=top_m if top_m is None else min(top_m, K * (K - 1) // 2)
        )

        if verbose:
            print(f"Evaluating {len(candidates)} candidate merges")

        best_value = -np.inf if not is_distance_based() else np.inf
        best_pair = None
        best_result = None
        best_scores = None
        best_dist = None

        # ========================================================
        # Evaluate candidates
        # ========================================================
        for dist, j, k in candidates:

            r_m, nu_m, pi_m, Sig_m = propose_merge_full(
                current['r'],
                current['m'],
                torch.exp(current['log_s']),
                current['nu_k'],
                current['pi_k'],
                current['Sigma_k'],
                j,
                k
            )

            candidate_result = {
                'r': r_m,
                'm': current['m'],
                'log_s': current['log_s'],
                'nu_k': nu_m,
                'Sigma_k': Sig_m,
                'pi_k': pi_m,
            }

            cand_scores = compute_scores(candidate_result)

            if is_distance_based():
                # minimize Bhattacharyya distance
                crit_val = dist
                better = crit_val < best_value
            else:
                # maximize chosen score
                crit_val = cand_scores[criterion]
                better = crit_val > best_value

            if better:
                best_value = crit_val
                best_pair = (j, k)
                best_result = candidate_result
                best_scores = cand_scores
                best_dist = dist

        # ========================================================
        # Apply merge
        # ========================================================
        if is_distance_based():
            prev_value = None  # or np.nan
        else:
            prev_value = current_scores[criterion]
        delta_criterion = (
            best_value - prev_value if not is_distance_based()
            else best_dist # or best_dist if you want to log something meaningful
        )

        current = best_result
        current_scores = best_scores
        current['final_elbo'] = current_scores['elbo']

        K -= 1

        torch.save(current, f"{out_dir}/checkpoints/initial_result_task_{task_id}_Kinit_{K_init}_new{K}.pt")

        allocations[K] = current['r'].argmax(dim=1).cpu().numpy().copy()

        step_ari = (
            adjusted_rand_score(
                c_true,
                current['r'].argmax(dim=1).cpu().numpy()
            ) if c_true is not None else None
        )
        step_nmi = normalized_mutual_info_score(c_true, current['r'].argmax(dim=1).cpu().numpy()) if c_true is not None else None
        step_acc = clustering_accuracy(c_true, current['r'].argmax(dim=1).cpu().numpy()) if c_true is not None else None

        if verbose:
            print(
                f"Merge {best_pair} | K: {K+1}→{K} | "
                f"{criterion} Δ={delta_criterion:+.4f} | "
                f"ELBO={current_scores['elbo']:.2f} | "
                f"BIC={current_scores['bic']:.2f} | "
                f"ICL={current_scores['icl']:.2f} | "
                f"ARI={step_ari:.4f} | "
                f"NMI={step_nmi:.4f} | "
                f"ACC={step_acc:.4f}"
            )

        history.append({
            'K': K,
            'merged_pair': best_pair,
            'delta_criterion': delta_criterion,
            'mahal_dist': best_dist,
            'ari': step_ari,
            'nmi': step_nmi,
            'acc': step_acc,
            'bad_merge': (K_true is not None and K < K_true),
            **{f'{s}_score': current_scores[s] for s in current_scores}
        })

        # stopping condition
        if K <= K_final:
            if verbose:
                print(f"Reached K={K} (target K_final={K_final}), stopping.")
            break

    return current, K, history, allocations


# ============================================================
# Initialisation builders
# ============================================================

def make_eii_gmm_init(nbfa_result, K, device, seed):
    np.random.seed(seed)
    m_np = nbfa_result['m'].detach().cpu().numpy()
    gmm = EII_GMM(n_components=K, n_init=10, random_state=seed)
    gmm.fit(m_np)
    return gmm

def make_random_init(nbfa_result, K, device, seed):
    np.random.seed(seed)
    m_np = nbfa_result['m'].detach().cpu().numpy()
    N, q = m_np.shape
    idx  = np.random.choice(N, K, replace=False)
    nu_k = m_np[idx].copy()
    omega2_k = np.ones((K, q)) * np.var(m_np)
    pi_k = np.ones(K) / K
    m_t  = nbfa_result['m'].detach()
    s_t  = torch.exp(nbfa_result['log_s'].detach())
    r = e_step_responsibilities_nbmcfa(
        m_t, s_t,
        torch.tensor(nu_k,     dtype=torch.float32, device=device),
        torch.tensor(omega2_k, dtype=torch.float32, device=device),
        torch.tensor(pi_k,     dtype=torch.float32, device=device))
    return {'nu_k': nu_k, 'omega2_k': omega2_k, 'pi_k': pi_k, 'r': r.cpu().numpy()}

def make_random_far_init(nbfa_result, K, device, seed):
    np.random.seed(seed)
    q = nbfa_result['m'].shape[1]
    nu_k     = np.random.randn(K, q) * 3
    omega2_k = np.ones((K, q))
    pi_k     = np.ones(K) / K
    m_t = nbfa_result['m'].detach()
    s_t = torch.exp(nbfa_result['log_s'].detach())
    r = e_step_responsibilities_nbmcfa(
        m_t, s_t,
        torch.tensor(nu_k,     dtype=torch.float32, device=device),
        torch.tensor(omega2_k, dtype=torch.float32, device=device),
        torch.tensor(pi_k,     dtype=torch.float32, device=device))
    return {'nu_k': nu_k, 'omega2_k': omega2_k, 'pi_k': pi_k, 'r': r.cpu().numpy()}

INIT_TYPES = {
    'eii_gmm':    make_eii_gmm_init
}

COLORS = {'eii_gmm': '#1f77b4', 'random': '#ff7f0e', 'random_far': '#2ca02c'}
LABELS = {'eii_gmm': 'NBFA+EII GMM', 'random': 'Random', 'random_far': 'Random far'}

def clustering_accuracy(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)  # maximize
    return cm[row_ind, col_ind].sum() / cm.sum()


# ============================================================
# Simulation settings
# ============================================================

import sys

NBFA_EPOCHS   = 500
NBMCFA_EPOCHS = 300
MC_SAMPLES    = 5
TOLERANCE     = 0

out_dir = f"/home/jr951/MNBFA/placenta/inhibit_subbatch_merges2"
os.makedirs(out_dir, exist_ok=True)

# Get SLURM task ID (default to 0 if not set)
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1")) - 1

# ============================================================
# Run
# ============================================================

summary_rows = []
tsne_data = []

# Define the directory where you exported your R files
data_dir = "/home/jr951/MNBFA/placenta/inhibit"

print("Loading 68k dataset from MTX...")
# 1. Load the sparse matrix safely using Scanpy
adata = sc.read_10x_mtx(data_dir, var_names='gene_ids', make_unique=True)

# Convert the sparse matrix into a dense PyTorch tensor
X_np = adata.X.toarray().astype(np.float32)

# 2. Load the true clusters 
clusters_df = pd.read_csv(f"/home/jr951/MNBFA/placenta/inhibit/harmony_500g_clusters.csv")
clusters_df = clusters_df.set_index("cell_id")
clusters_df = clusters_df.loc[adata.obs_names]
c_true_np = clusters_df["cluster_id"].astype(int).to_numpy()
K_true = len(np.unique(c_true_np))
print(f"K_true={K_true}")
# Change to 'Batch' for batch correction
batch_codes, batch_labels = pd.factorize(
    clusters_df["orig.ident"]
)
batch_true_np = batch_codes.astype(int)
batch_no = len(np.unique(batch_true_np))

keep_mask = clusters_df["orig.ident"].to_numpy() != "Dups_8D_reps_N722"
X_np = X_np[keep_mask]
c_true_np = c_true_np[keep_mask]
batch_true_np = batch_true_np[keep_mask]

# 3. Load the tagwise dispersions (using adata.var_names to guarantee gene alignment)
dispersions_csv = pd.read_csv(f"/home/jr951/MNBFA/placenta/inhibit/harmony_500g_edgeR_tagwise_dispersion.csv")
dispersions_csv = dispersions_csv.set_index("gene")
dispersions     = dispersions_csv.loc[adata.var_names]["dispersion"].values

# 4. Load the TMM effective library sizes (using adata.obs_names to guarantee cell alignment)
effective_lib_size = pd.read_csv(f"/home/jr951/MNBFA/placenta/inhibit/harmony_500g_tmm_effective_library_sizes.csv")
effective_lib_size = effective_lib_size.set_index("cell_id")
C = effective_lib_size.loc[adata.obs_names]["tmm_lib_size"].values
C = C[keep_mask]

X    = torch.tensor(X_np, dtype=torch.float32).to(device)
N, D = X.shape
print(f"N={N}, D={D}")

repeat = task_id
print(f"\n--- Starting Repeat {repeat+1}/5 ---")

repeat_seed = 21 + repeat
torch.manual_seed(repeat_seed)
np.random.seed(repeat_seed)

alloc_cols = {}
stability_records = {}
history_rows = []

# 1. Fit Baseline NBFA and measure its runtime
t_nbfa_start = time.time()
nbfa_result = train_nb_fa(
    X, q=15, C=C, batch=batch_true_np,
    mc_samples=MC_SAMPLES, epochs=NBFA_EPOCHS,
    lr=1e-2, disp=dispersions, batch_size = 8192,
    verbose=False)
nbfa_runtime = time.time() - t_nbfa_start
print(f"Baseline NBFA Fit Time: {nbfa_runtime:.2f}s")

# Save base NBFA Latents ONCE per repeat (moved out of the inner loop)
Z = nbfa_result['m'].detach().cpu().numpy()
pd.DataFrame(Z).to_csv(f"{out_dir}/nbfa_latents_medium_rep{repeat}.csv", index=False)

K_init = 25

# Run EII GMM baseline ONCE per repeat to save redundant calculations
t_gmm_baseline_start = time.time()
gmm_baseline = EII_GMM(n_components=K_init, n_init=10, max_iter=100, tol=1e-4, random_state=repeat_seed)
gmm_baseline.fit(Z)
gmm_baseline_runtime = time.time() - t_gmm_baseline_start

c_pred_gmm = gmm_baseline.predict(Z)
pd.DataFrame({"cluster": c_pred_gmm}).to_csv(f"{out_dir}/nbfa_eii_gmm_alloc_rep{repeat}.csv", index=False)

# 2. Iterate through initialization conditions
for init_type, init_fn in INIT_TYPES.items():
    print(f"  Init Strat: {LABELS[init_type]}")

    # Track setup time for initialization strategies
    t_init_start = time.time()
    # Optimization: Reuse the gmm object if it was already calculated
    if init_type == 'eii_gmm':
        gmm_init = gmm_baseline
    else:
        gmm_init = init_fn(nbfa_result, K_init, device, seed=repeat_seed + 500)
    init_runtime = time.time() - t_init_start
    
    # Track training runtime for scFLAME/NBMCFA
    t_scflame_start = time.time()
    initial_result = train_nbmcfa(
        X, nbfa_result, gmm_init, K_init,
        epochs=NBMCFA_EPOCHS, mc_samples=MC_SAMPLES,
        lr_latent=1e-3, latent_steps=3,
        temp_annealing=True, max_temp=1.5,
        L_steps=3, L_reg = 0.01, batch_size = 8192,verbose=False)
    scflame_runtime = time.time() - t_scflame_start
    print(f"    -> Init Strategy Time: {init_runtime:.3f}s | scFLAME Train Time: {scflame_runtime:.2f}s")

    torch.save(initial_result, f"{out_dir}/checkpoints/initial_result_task_{task_id}_Kinit_{K_init}.pt")

    scflame_latents = initial_result['m'].detach().cpu().numpy()
    pd.DataFrame(scflame_latents).to_csv(f"{out_dir}/scflame_latents_{task_id}_Kinit_{K_init}.csv", index=False)

    c_pred_init = initial_result['r'].argmax(dim=1).cpu().numpy()
    ari_init    = adjusted_rand_score(c_true_np, c_pred_init)
    elbo_final = initial_result['trace']['elbo'][-1]
    print(f"  ARI after NBMCFA init: {ari_init:.3f}")
    print(f"  Final ELBO after NBMCFA init: {elbo_final:.3f}")

    m_init     = initial_result['m']
    log_s_init = initial_result['log_s']
    s_init     = torch.exp(log_s_init)
    r_init     = initial_result['r']

    nu_k_init, Sigma_k_init, pi_k_init = m_step_cluster_params_full(m_init, s_init, r_init)

    merge_input = {
        'r':       r_init,
        'm':       m_init,
        'log_s':   log_s_init,
        'nu_k':    nu_k_init,
        'Sigma_k': Sigma_k_init,
        'pi_k':    pi_k_init,
    }

    final_result, K_reached, history, allocations = greedy_merge_full(
        X, nbfa_result, merge_input,
        mc_samples=10,
        top_m=None,
        verbose=True,
        c_true=c_true_np,
        K_true=K_true,
        K_final = 2)

    m_np = initial_result['m'].cpu().numpy()   # define here
    # stability inside the loop, per K_init
    for K_step, labels in allocations.items():
        alloc_cols[f'Kinit{K_init}_K{K_step}'] = labels

    c_pred_final = final_result['r'].argmax(dim=1).cpu().numpy()
    ari_final    = adjusted_rand_score(c_true_np, c_pred_final)
    print(f"  After merge: ARI={ari_final:.3f} | K={K_reached} (true={K_true})")

    for step in history:
        history_rows.append({
            'K_init': K_init,
            'ari_init': ari_init,
            **step,
        })
        
# ============================================================
# Save
# ============================================================

history_df = pd.DataFrame(history_rows)

history_df.to_csv(f"{out_dir}/merge_history_{task_id}.csv", index=False)
print(f"\nSaved: {out_dir}/merge_history_{task_id}.csv")

alloc_df = pd.DataFrame(alloc_cols)
alloc_df.index.name = 'cell'
alloc_df.to_csv(f"{out_dir}/cluster_allocations_{task_id}.csv")
print(f"Saved: {out_dir}/cluster_allocations_{task_id}.csv")
