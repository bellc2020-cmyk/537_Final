#Chapter 5 Homework
#PHYS 537
#Christopher Bell

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


np.set_printoptions(precision=6)
pd.options.display.float_format = '{:.6g}'.format
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

hm = 7.619964    # hbar^2/m in eV Angstrom^2

#Lengths in Angstrom; k in inverse Angstrom; energies in eV
#Energy reference is the supplied atomic energies, without a VBM shift
#Spatial basis: sA, pxA, pyA, pzA, sB, pxB, pyB, pzB

#Bond sum adapted from Appendix B.54

#Calculates hopping integrals for bond length d
def calcV(d):
    Vss_sig = -1.40*hm/d**2
    Vsp_sig = 1.84*hm/d**2
    Vpp_sig = 3.24*hm/d**2
    Vpp_pi = -0.81*hm/d**2
    return Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi


#Builds the 4x4 hopping matrix for one A-to-B bond
def Hbuild(u, d):
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d)
    H_12 = np.zeros((4, 4))
    H_12[0, 0] = Vss_sig
    H_12[0, 1:] = Vsp_sig*u
    H_12[1:, 0] = -Vsp_sig*u
    H_12[1:, 1:] = (Vpp_pi*np.identity(3)
                    + (Vpp_sig - Vpp_pi)*np.outer(u, u))
    return H_12


#Builds the full 8x8 Hamiltonian from the four tetrahedral bonds
def build(k, a, e_A, e_B):
    k = np.asarray(k, dtype=float)
    #Defines bond distance and vectors
    d = np.sqrt(3)*a/4
    delta = (a/4)*np.array([
        [1, 1, 1], [1, -1, -1],
        [-1, 1, -1], [-1, -1, 1]])

    #Builds T from bonds and phases
    T = np.zeros((4, 4), dtype=complex)
    for bond in delta:
        u = bond/d
        phase = np.exp(1j*np.dot(k, bond))
        T += Hbuild(u, d)*phase

    #Builds H from blocks
    e_sA, e_pA = e_A
    e_sB, e_pB = e_B
    H_A = np.diag([e_sA, e_pA, e_pA, e_pA])
    H_B = np.diag([e_sB, e_pB, e_pB, e_pB])
    H = np.block([[H_A, T], [T.conj().T, H_B]])
    return H


#Returns sorted eigenvalues of a Hermitian matrix
def solve(H):
    Energy = np.linalg.eigvalsh(H)
    return Energy


#Problem 1 - Silicon from tetrahedral bonds

d_si = 2.35
a_si = 4*d_si/np.sqrt(3)
e_si = (-14.79, -7.59)    # (e_s, e_p)


#Builds the silicon Hamiltonian along Gamma-X
def build_1(xi):
    k = (2*np.pi/a_si)*np.array([0.0, xi, 0.0])
    H = build(k, a_si, e_si, e_si)
    return H


#Analytical spectrum
def analytical_solve(xi):
    e_s, e_p = e_si
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d_si)
    theta = np.pi*xi/2

    A = 4*Vss_sig*np.cos(theta)
    B = (4/np.sqrt(3))*Vsp_sig*np.sin(theta)
    C = (4/3)*(Vpp_sig + 2*Vpp_pi)*np.cos(theta)
    D = (4/3)*(Vpp_sig - Vpp_pi)*np.sin(theta)

    #Longitudinal roots
    Energy = []
    for parity in [-1, 1]:
        center = (e_s + e_p + parity*(A + C))/2
        split = np.sqrt((e_s - e_p + parity*(A - C))**2
                        + 4*B**2)/2
        Energy.extend([center - split, center + split])

    #Transverse root
    E_minus = e_p - np.sqrt(C**2 + D**2)
    E_plus = e_p + np.sqrt(C**2 + D**2)
    Energy.extend([E_minus, E_minus, E_plus, E_plus])
    return np.sort(Energy)


#Plots eight bands
def Band_plots(xi, Energy, E_v, E_c):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    for band in range(8):
        if band < 4:
            color = 'tab:blue'
            label = 'Occupied' if band == 0 else None
        else:
            color = 'tab:orange'
            label = 'Unoccupied' if band == 4 else None
        ax.plot(xi, Energy[:, band], color=color, label=label)

    ax.axhspan(E_v, E_c, color='gray', alpha=0.15)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Gamma', 'X'])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Wavevector path: k = (2pi/a)(0, xi, 0)')
    ax.set_ylabel('Energy (eV)')
    ax.set_title('Silicon Bands')
    ax.legend()
    fig.savefig('HW5P1.png', dpi=600)
    plt.show()
    plt.close(fig)


def Problem_1():
    print('\nProblem 1 - Silicon')
    print(f'a = {a_si:.6g} Angstrom')

    hopping_df = pd.DataFrame({
        'Hopping': ['Vss_sig', 'Vsp_sig', 'Vpp_sig', 'Vpp_pi'],
        'Value (eV)': calcV(d_si)})
    print(hopping_df)

    endpoint_df = pd.DataFrame({
        'Band': np.arange(1, 9),
        'Gamma (eV)': solve(build_1(0)),
        'X (eV)': solve(build_1(1))})
    print(endpoint_df)

    #Compare analytical and numerical energies at 801 points
    xi = np.linspace(0, 1, 801)
    Energy = np.array([solve(build_1(x)) for x in xi])
    E_an = np.array([analytical_solve(x) for x in xi])
    error = np.max(np.abs(Energy - E_an))
    print(f'Maximum analytical error = {error:.6g} eV')

    #Four spatial bands occupied
    v_index = np.argmax(Energy[:, 3])
    c_index = np.argmin(Energy[:, 4])
    E_v = Energy[v_index, 3]
    E_c = Energy[c_index, 4]
    gap = E_c - E_v

    print(f'VBM = {E_v:.6g} eV at xi = {xi[v_index]:.6g}')
    print(f'CBM = {E_c:.6g} eV at xi = {xi[c_index]:.6g}')
    print(f'Path-sampled gap = {gap:.6g} eV')
    Band_plots(xi, Energy, E_v, E_c)


#Problem 2 - GaAs and explicit spin-orbit coupling
#Sections 5.13.1-5.13.2, pp. 212-215; Listing B.54

a_gaas = 5.65
d_gaas = np.sqrt(3)*a_gaas/4
e_Ga = (-11.55, -5.67)
e_As = (-18.92, -8.98)
lambda_Ga = 0.058
lambda_As = 0.140

#Dimensionless angular momentum matrices in the px, py, pz basis
Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
L = [Lx, Ly, Lz]

#Pauli matrices in the up, down basis
sigma_x = np.array([[0, 1], [1, 0]])
sigma_y = np.array([[0, -1j], [1j, 0]])
sigma_z = np.array([[1, 0], [0, -1]])
sigma = [sigma_x, sigma_y, sigma_z]


#Builds SOC in the basis (eight up; eight down)
def SOC_matrix():
    H_SO = np.zeros((16, 16), dtype=complex)

    for pauli, angular in zip(sigma, L):
        L_8 = np.zeros((8, 8), dtype=complex)
        L_8[1:4, 1:4] = lambda_Ga*angular
        L_8[5:8, 5:8] = lambda_As*angular
        H_SO += np.kron(pauli, L_8)

    return H_SO


H_SO = SOC_matrix()


#Builds the 16x16 GaAs Hamiltonian, can include SOC
def build_2(k, soc=True):
    H_8 = build(k, a_gaas, e_Ga, e_As)
    H_16 = np.kron(np.identity(2), H_8)
    if soc:
        H_16 += H_SO
    return H_16


#Analytical eigenvalues of a real two-site block
def two_site(e_A, e_B, t):
    center = (e_A + e_B)/2
    split = np.sqrt(((e_A - e_B)/2)**2 + t**2)
    return np.array([center - split, center + split])


#Analytical gamma spectrum
def analytical_solve_2(soc=False):
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d_gaas)
    t_s = 4*Vss_sig
    t_p = (4/3)*(Vpp_sig + 2*Vpp_pi)
    e_sGa, e_pGa = e_Ga
    e_sAs, e_pAs = e_As

    E_s = two_site(e_sGa, e_sAs, t_s)

    if not soc:
        E_p = two_site(e_pGa, e_pAs, t_p)
        Energy = np.concatenate([E_s, np.repeat(E_p, 3)])
    else:
        E_32 = two_site(e_pGa + lambda_Ga,
                       e_pAs + lambda_As, t_p)
        E_12 = two_site(e_pGa - 2*lambda_Ga,
                       e_pAs - 2*lambda_As, t_p)
        Energy = np.concatenate([np.repeat(E_s, 2),
                                 np.repeat(E_32, 4),
                                 np.repeat(E_12, 2)])

    return np.sort(Energy)


#Verifies the +lambda quartet and -2lambda doublet of an isolated p shell
def p_shell(lam):
    H = np.zeros((6, 6), dtype=complex)
    for pauli, angular in zip(sigma, L):
        H += lam*np.kron(pauli, angular)
    return solve(H)


#Compares spin-doubled Gamma levels without and with SOC
def Gamma_plots(E_no, E_soc):
    #Indices follow the sorted levels for the specified GaAs parameters
    levels_no = [(E_no[2], 'p (6)', 'tab:blue'),
                 (E_no[8], 's (2)', 'tab:orange'),
                 (E_no[10], 'p (6)', 'tab:purple')]
    levels_soc = [(E_soc[2], 'j=1/2 (2)', 'tab:blue'),
                  (E_soc[4], 'j=3/2 (4)', 'tab:blue'),
                  (E_soc[8], 's (2)', 'tab:orange'),
                  (E_soc[10], 'j=1/2 (2)', 'tab:purple'),
                  (E_soc[12], 'j=3/2 (4)', 'tab:purple')]

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for x, levels in [(0, levels_no), (1, levels_soc)]:
        for energy, label, color in levels:
            ax.hlines(energy, x - 0.15, x + 0.15,
                      color=color, linewidth=2)
            ax.text(x + 0.18, energy, f'{label}: {energy:.6g}',
                    va='center', fontsize=8)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Without SOC', 'With SOC'])
    ax.set_xlim(-0.25, 1.95)
    ax.set_ylim(-11.3, -3.5)
    ax.set_ylabel('Energy (eV)')
    ax.set_title('GaAs Gamma Levels (degeneracy)')
    fig.savefig('HW5P2.png', dpi=600)
    plt.show()
    plt.close(fig)


#Checks Hermiticity and time-reversed spectra at ten reproducible points
def verify_2():
    rng = np.random.default_rng(123)
    points = rng.uniform(-1, 1, size=(10, 3))
    results = []

    for i, q in enumerate(points):
        #q is dimensionless; build_2 takes k in inverse Angstrom
        k = (2*np.pi/a_gaas)*q
        H_pos = build_2(k)
        H_neg = build_2(-k)
        herm_error = np.max(np.abs(H_pos - H_pos.conj().T))
        tr_error = np.max(np.abs(solve(H_pos) - solve(H_neg)))
        results.append({
            'Point': i + 1, 'qx': q[0], 'qy': q[1], 'qz': q[2],
            'Hermitian error (eV)': herm_error,
            'k/-k error (eV)': tr_error})

    check_df = pd.DataFrame(results)
    print('\nRandom-point verification: seed = 123')
    print(check_df)
    print('Maximum Hermitian error:',
          check_df['Hermitian error (eV)'].max())
    print('Maximum k/-k error:', check_df['k/-k error (eV)'].max())


def Problem_2():
    print('\nProblem 2 - GaAs')
    Gamma = np.array([0.0, 0.0, 0.0])

    hopping_df = pd.DataFrame({
        'Hopping': ['Vss_sig', 'Vsp_sig', 'Vpp_sig', 'Vpp_pi'],
        'Value (eV)': calcV(d_gaas)})
    print(hopping_df)

    #Spinless Gamma levels and analytical comparison
    E_0 = solve(build(Gamma, a_gaas, e_Ga, e_As))
    E_an_0 = analytical_solve_2()
    print('\nSpinless Gamma levels')
    print(pd.DataFrame({'Numerical (eV)': E_0,
                        'Analytical (eV)': E_an_0}))
    print(f'Maximum error = {np.max(np.abs(E_0 - E_an_0)):.6g} eV')

    #Isolated p shells
    for atom, lam in [('Ga', lambda_Ga), ('As', lambda_As)]:
        E_shell = p_shell(lam)
        E_shell_an = np.array([-2*lam, -2*lam, lam, lam, lam, lam])
        print(f'\n{atom} isolated p-shell SOC shifts')
        print(pd.DataFrame({'Numerical (eV)': E_shell,
                            'Analytical (eV)': E_shell_an}))

    #Full spinful Gamma spectrum with and without SOC
    E_no = solve(build_2(Gamma, soc=False))
    E_soc, c_soc = np.linalg.eigh(build_2(Gamma))
    E_an_soc = analytical_solve_2(soc=True)
    print('\nSpinful Gamma levels')
    print(pd.DataFrame({'Without SOC (eV)': E_no,
                        'With SOC (eV)': E_soc,
                        'Analytical SOC (eV)': E_an_soc}))
    error = np.max(np.abs(E_soc - E_an_soc))
    print(f'Maximum SOC analytical error = {error:.6g} eV')

    #Eight spinful states occupied
    gap_no = E_no[8] - E_no[7]
    gap_soc = E_soc[8] - E_soc[7]
    split_off = E_soc[4] - E_soc[2]

    #Sum Ga probabilities for each valence-edge state, then average
    #Ga rows: s, px, py, pz in both the up and down spin blocks
    ga_indices = [0, 1, 2, 3, 8, 9, 10, 11]
    quartet = c_soc[:, 4:8]
    ga_weights = np.sum(np.abs(quartet[ga_indices, :])**2, axis=0)
    mean_ga_weight = np.mean(ga_weights)

    print(f'Gamma gap without SOC = {gap_no:.6g} eV')
    print(f'Gamma gap with SOC = {gap_soc:.6g} eV')
    print(f'Valence split-off separation = {split_off:.6g} eV')
    print(f'Mean Ga weight = {mean_ga_weight:.6g}')
    print(f'Mean Ga percentage = {100*mean_ga_weight:.6g}%')

    #Part (d) - Gamma-level comparison and random-point checks
    Gamma_plots(E_no, E_soc)
    verify_2()


Problem_1()
Problem_2()

