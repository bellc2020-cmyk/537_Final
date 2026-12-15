#Chapter 4 Homework
#PHYS 537
#Christopher Bell

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import pandas as pd
from scipy.ndimage import gaussian_filter1d


np.set_printoptions(precision=6)
pd.options.display.float_format = '{:.6g}'.format

a = 2.46    # ang
c = 6.70    # ang
d = a / np.sqrt(3)
t = -2.70    # eV
gamma1 = 0.390    # eV
hbar = 6.582119569e-16    # eV s
dm = d*1e-10    # d in m


#Problem 1

#calculates f(kx, ky) for all problems
def f(kx, ky):
    f_val = np.exp(1j*d*ky) + 2*np.exp(-1j*d*ky/2)*np.cos(a*kx/2)
    return f_val

#Builds 2x2 matrix
def build(kx, ky):
    f_val = f(kx, ky)
    #remove floating point error
    if abs(f_val) < 1e-12:
        f_val = 0.0    
    h_ab = t*f_val
    
    H = np.array([
        [0, h_ab], 
        [np.conjugate(h_ab), 0]], dtype=complex)
    return H


#solves eigenvalue problem
def solve(H):
    energy = np.linalg.eigvalsh(H)
    return energy

#adapted from B.44
def sample_path(points, n=300):
    #Return wavevectors, accumulated distances, and tick positions.
    ks = []
    xs = []
    ticks = [0.0]
    total = 0.0
    
    for start, end in zip(points[:-1], points[1:]):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        length = np.linalg.norm(end - start)

        # Exclude the endpoint; the next segment includes it
        for t in np.linspace(0, 1, n, endpoint=False):
            ks.append((1 - t)*start + t*end)
            xs.append(total + t*length)

        total += length
        ticks.append(total)

    # Include the final endpoint
    ks.append(np.asarray(points[-1], dtype=float))
    xs.append(total)

    return np.array(ks), np.array(xs), np.array(ticks)


def Band_plots():
    #Defining Wavevector Path
    Gamma = np.array([0.0,0.0])
    K = np.array([4*np.pi/(3*a), 0.0])
    M = np.array([np.pi/a, np.pi/(np.sqrt(3)*a)])
    K_prime = -K
    ks, xs, ticks = sample_path([Gamma, K, M, Gamma])
    
    #Calculates E along the sample path
    Energy = np.array([solve(build(kx, ky)) for kx, ky in ks])
    
    #creates 2d wavevector grid for positive-band E map
    Kx_vals = np.linspace(-1.25*K[0], 1.25*K[0], 501)
    Ky_vals = np.linspace(-0.8, 0.8, 401)
    KX, KY = np.meshgrid(Kx_vals, Ky_vals)
    
    #calculates E+
    E_pos = abs(t)*np.abs(f(KX, KY))
    
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    
    #Left Panel plots bands vs wv path
    axes[0].plot(xs, Energy[:, 0], label='E-')
    axes[0].plot(xs, Energy[:, 1], label='E+')
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels([
        'Gamma', 'K', 'M', 'Gamma'])
    axes[0].set_xlim(xs[0], xs[-1])
    axes[0].set_xlabel("Wavevector path")
    axes[0].set_ylabel("Energy (eV)")
    axes[0].set_title("Single-layer Bands")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    for tick in ticks:
        axes[0].axvline(tick, color="gray", linestyle=":", linewidth=0.7)
    axes[0].legend()
    
    #Right Panel color map of E=
    image = axes[1].pcolormesh(KX, KY, E_pos, shading="auto", cmap="viridis", vmin=0)
    fig.colorbar(image, ax=axes[1], label='E+ (eV)')

    for label, point in [("$K$", K), ("$K'$", K_prime)]:
        axes[1].plot(*point, "rx", markersize=8)
        axes[1].annotate(
            label, xy=point, xytext=(6, 8),
            textcoords="offset points", color="red"
        )

    axes[1].set_xlabel('kx (Angstrom)')
    axes[1].set_ylabel('ky (Angstrom)')
    axes[1].set_title("Positive-band energy")
    axes[1].set_aspect("equal")

    fig.savefig("HW4P1.png", dpi=600)
    plt.show()

def Dispersion_est():
    
    #small wv displacements along kX
    Kx = 4*np.pi/(3*a)
    qx = np.linspace(-0.1, 0.1, 1001)
    
    slope_est = 1.5*abs(t)*d    #estimate vF=3|t|d/2
    E_ex = abs(t)*np.abs(f(Kx + qx, 0))    #Exact E-band near K
    E_est = slope_est * np.abs(qx)    #linear approximation of E-band
    vF_nom = 1.5*abs(t)*dm/hbar    #convert to Fermi velocity in m/s
    
    #plot exact vs. approximation
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(qx, E_ex, label="Exact")
    ax.plot(qx, E_est, "--", label="Linear approximation")

    ax.set_xlabel('qx = kx-Kx (Angstrom)')
    ax.set_ylabel("Energy (eV)")
    ax.set_title("Dispersion near K")
    ax.text(-0.1, 0, f'vf = {vF_nom:.6g} m/s')
    ax.legend()
    fig.savefig("HW4P2.png", dpi=600)
    plt.show()
       

def Problem_1():
    
    #Iplementation of H and verification with sample k values
    kx_ex = 0.2
    ky_ex = 0.4
    f_val = f(kx_ex,ky_ex)
    H_test = build(kx_ex, ky_ex)
    num_E = solve(H_test)
    an_E = np.array([-abs(t)*abs(f_val), abs(t)*abs(f_val)])
    if np.allclose(num_E, an_E):
        print('Numerical E:', num_E, 'eV \nAnalytical E:', an_E, 'eV')
    
    #Calculating at Gamma, K, M
    points = {'Gamma':(0,0), 
              'K': (4*np.pi/(3*a), 0), 
              'M': (np.pi/a, np.pi/(np.sqrt(3)*a))}
    
    results = []
    
    for name, (kx,ky) in points.items():
        f_p = f(kx,ky)
        f_mag = abs(f_p)
        H_point = build(kx, ky)
        E_point = solve(H_point)
        results.append({
            'Point': name,
            '|f|': f_mag,
            'E_minus (eV)': E_point[0],
            'E_plus (eV)': E_point[1]
            })
    sum_df = pd.DataFrame(results)
    print(sum_df)
    
    Band_plots()
    
    Dispersion_est()
        

#Problem 2


#create 8x8 matrix
def build_2(kx, ky, gamma=gamma1):
    f_val = f(kx, ky)
    #remove floating point error
    if abs(f_val) < 1e-12:
        f_val = 0.0  
    h_ab = t*f_val
    H = np.array([
        [0, h_ab, 0, 0],
        [np.conjugate(h_ab), 0, gamma, 0],
        [0, gamma, 0, h_ab],
        [0, 0, np.conjugate(h_ab), 0]
        ], dtype=complex)
    
    return H


#analytical solution for E
def analytical_solve_2(kx, ky, gamma=gamma1):
    f_val = f(kx,  ky)
    u = abs(t*f_val)
    A = np.sqrt(u**2 + (0.5*gamma)**2)
    Energy = np.array([-A-0.5*gamma, -A+0.5*gamma, A-0.5*gamma, A+0.5*gamma])
    return Energy


def Band_plots_2():
    #Defining Wavevector Path
    Gamma = np.array([0.0,0.0])
    K = np.array([4*np.pi/(3*a), 0.0])
    M = np.array([np.pi/a, np.pi/(np.sqrt(3)*a)])
    ks, xs, ticks = sample_path([Gamma, K, M, Gamma])
    
    #Calculates E along the sample path
    Energy = np.array([solve(build_2(kx, ky)) for kx, ky in ks])    #Coupled E
    E_uc = np.array([solve(build_2(kx, ky, 0.0)) for kx, ky in ks])    #uncoupled E
    
    bands = ['s, lambda = -1, 1', 's, lambda = -1, -1', 's, lambda = 1, -1', 's, lambda = 1, 1']
    
    fig, ax = plt.subplots(figsize=(8, 5),constrained_layout=True)
    
    #plot 4 coupled bands
    for band in range(4):
        ax.plot(xs, Energy[:,band], label=bands[band])
    
    #only 2 uncoupled bands (gamma = 0)
    ax.plot(xs, E_uc[:,0], '--', label='Uncoupled Band s=-1')
    ax.plot(xs, E_uc[:,2], '--', label='Uncoupled Band s=1')
    
    ax.set_xticks(ticks)
    ax.set_xticklabels([
        'Gamma', 'K', 'M', 'Gamma'
    ])
    ax.set_xlim(xs[0], xs[-1])
    ax.set_xlabel("Wavevector path")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("AB-stacked Two-Layer Bands")

    for tick in ticks:
        ax.axvline(tick, color="gray",
                   linestyle=":", linewidth=0.7)

    ax.axhline(0, color="gray", linewidth=0.7)
    ax.legend()
    fig.savefig("HW4P3.png", dpi=600)
    plt.show()
    


# calculates wavevector weights for kx, ky    
def E_weights(kx, ky):
    
    #builds H matrix, gets E values and wavevectors v
    H = build_2(kx, ky)
    E, v = np.linalg.eigh(H)

    weights = np.abs(v.T)**2
    
    E_df = pd.DataFrame({
        'Energy (eV)': E,
        'A1': weights[:,0],
        'B1': weights[:,1],
        'A2': weights[:,2],
        'B2': weights[:,3],
        })
    
    return E_df


def plot_weights(E_df):
    
    #pulls weights and energies from DataFrame
    orbitals = ['A1', 'B1', 'A2', 'B2']
    weights = E_df[orbitals].to_numpy()
    energies = E_df['Energy (eV)'].to_numpy()
    
    #plots weights as heatmap
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    image = ax.imshow(weights, cmap ='viridis', vmin=0, vmax=1, aspect='auto')
    
    ax.set_xticks(range(4))
    ax.set_xticklabels(orbitals)
    
    ax.set_yticks(range(len(energies)))
    ax.set_yticklabels([f'State {i + 1}: {energy} eV' for i, energy in enumerate(energies)])
    
    for row in range(weights.shape[0]):
        for col in range(weights.shape[1]):
            value = weights[row, col]
            ax.text(
                col, row, f'{value:.2f}',
                ha='center', va='center',
                color='white' if value < 0.5 else 'black'
            )

    ax.set_xlabel('Orbital')
    ax.set_ylabel('Eigenstate')
    ax.set_title('K-point orbital weights')
    fig.colorbar(image, ax=ax, label='Orbital weight')

    fig.savefig('HW4P4.png', dpi=600)
    plt.show()


def Problem_2():

    #Iplementation of H and verification with sample k values
    kx_ex = 0.2
    ky_ex = 0.4    

    H_test = build_2(kx_ex, ky_ex)
    num_E = solve(H_test)
    an_E = analytical_solve_2(kx_ex, ky_ex)
    if np.allclose(num_E, an_E):
        print('(s, lamda) = [(-1, 1), (-1, -1), (1, -1), (1, 1)]')
        print('Numerical E:', num_E, 'eV \nAnalytical E:', an_E, 'eV')
    

    Band_plots_2()

    Kx = 4*np.pi/(3*a)
    K_df = E_weights(Kx, 0.0)
    print(K_df)
    plot_weights(K_df)
 
    
#Problem 3

#calculates g(kz)
def g(kz):
    g_val = 2*gamma1*np.cos(kz*c/2)
    return g_val


def Band_plots_3():
    #Defining Wavevector Path
    Gamma = np.array([0.0, 0.0, 0.0])
    K = np.array([4*np.pi/(3*a), 0.0, 0.0])
    M = np.array([np.pi/a, np.pi/(np.sqrt(3)*a), 0.0])
    A = np.array([0.0, 0.0, np.pi/c])
    H_pt = np.array([K[0], K[1], np.pi/c])
    L = np.array([M[0], M[1], np.pi/c])
    
    points = [Gamma, K, M, Gamma, A, H_pt, L, A]
    ks, xs, ticks = sample_path(points)
    
    #Calculates E along the sample path    
    Energy = np.array([solve(build_2(kx, ky, g(kz))) for kx, ky, kz in ks])
    
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    
    #plot 4 bands
    for band in range(4):
        ax.plot(xs, Energy[:, band], label=f'Band {band + 1}')
                

    ax.set_xticks(ticks)
    ax.set_xticklabels(['Gamma', 'K', 'M', 'Gamma', 'A', 'H', 'L', 'A'])
    ax.set_xlim(xs[0], xs[-1])
    ax.set_xlabel('Wavevector Path')
    ax.set_ylabel('Energy (eV)')
    ax.set_title('Three-dimensional Bernal Graphite Band Path')

    for tick in ticks:
        ax.axvline(tick, color='gray',
                   linestyle=":", linewidth=0.7)

    ax.axhline(0, color='gray', linewidth=0.7)
    ax.legend()
    fig.savefig('HW4P5.png', dpi=600)
    plt.show()


    
def DOS_3D(n=100, bins=4000, sigma=0.05):
    #half-step shifted uniform mesh
    axis = (np.arange(n)+0.5)/n - 0.5
    
    qx, qy, qz = np.meshgrid(axis, axis, axis, indexing='ij')
    q = np.stack((qx, qy, qz), axis=-1)
    
    
    kx = (2*np.pi/a)*(q[..., 0] - q[...,1])
    ky = (2*np.pi/(a*np.sqrt(3)))*(q[..., 0] + q[...,1])
    kz = (2*np.pi/c)*q[..., 2]
    
    #analytical band energy
    u = np.abs(t)*np.abs(f(kx, ky))
    G = np.abs(g(kz))
    A = np.sqrt(u**2 + (0.5*G)**2)
    
    Energy = np.stack((-A - G//2, -A + G//2, A - G//2, A + G//2), axis = -1)
    
    counts, edges = np.histogram(Energy.ravel(), bins=bins, range=(Energy.min() - 6*sigma, Energy.max()+6*sigma))
    
    dE = edges[1]-edges[0]
    E = (edges[:-1]+edges[1:])/2
    
    
    density_raw = counts/(n**3*dE)
    
    density = gaussian_filter1d(density_raw, sigma=sigma/dE, mode='constant', truncate=6)

    
    plt.figure()
    plt.plot(E, density)
    plt.axvline(0, color='gray', linewidth=0.7)
    plt.xlabel('Energy (eV)')
    plt.ylabel('DOS (states/eV/primitive cell)')
    plt.title('Three-dimensional Bernal Graphite Density of States')
    plt.text(-8.5, 0.6, f'Integrated DOS = {np.sum(density)*dE:.6g}')
    plt.savefig('HW4P6.png', dpi=600)
    plt.show()
    
    

def Problem_3():
    
    Band_plots_3()
    DOS_3D()
    
    #Harrisons rule
    hme = 7.62    #eV*ang^2
    d_h = 3.35    #ang
    V_sig = 2.22*hme/(d_h**2) 
    print("Harrison's Rule Comparison:")
    print(f'V = {V_sig:.6g}')
    print(f'V/gamma = {V_sig/gamma1:.6g}')
    
    

Problem_1()
Problem_2()
Problem_3()