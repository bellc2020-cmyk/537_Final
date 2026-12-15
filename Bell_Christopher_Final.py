# PHYS 537 Final Exam

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import minimize_scalar


OUTPUT_DIR = Path(__file__).resolve().parent
pd.options.display.float_format = '{:.6g}'.format

hm = 7.619964    # hbar^2/m_e in eV Angstrom^2
tol = 1e-10      # Absolute tolerance for matrix and geometry checks
hbar = 6.582119569e-16    # eV s
e = 1.602176634e-19      # Positive elementary charge in C


# Problem 1 - Molecular orbitals of chair cyclohexane

# Harrison integrals from bond length
def calcV(d):
    Vss_sig = -1.32*hm/d**2
    Vsp_sig =  1.42*hm/d**2
    Vpp_sig =  2.22*hm/d**2
    Vpp_pi  = -0.63*hm/d**2
    return Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi


# u points from the row atom to the column atom.
def Hbuild(u, d):
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d)
    H_12 = np.zeros((4, 4))
    H_12[0, 0] = Vss_sig
    H_12[0, 1:] = Vsp_sig*u
    H_12[1:, 0] = -Vsp_sig*u
    H_12[1:, 1:] = (Vpp_pi*np.eye(3)
                    + (Vpp_sig - Vpp_pi)*np.outer(u, u))
    return H_12


# Check Hermiticity before diagonalization.
def solve(H, vectors=False):
    herm_error = np.max(np.abs(H - H.conj().T))
    if not herm_error <= tol:
        raise ValueError(f'Hermiticity check failed: {herm_error:.3e} eV')
    if vectors:
        return np.linalg.eigh(H), herm_error
    return np.linalg.eigvalsh(H), herm_error


class Cyclohexane:
    def __init__(self):
        self.n_C = 6
        self.n_H = 2*self.n_C
        self.d_CC, self.d_CH = 1.54, 1.09          # Angstrom
        self.e_s, self.e_p, self.e_H = -19.38, -11.07, -13.60  # eV
        self.n_e = 4*self.n_C + self.n_H            # Neutral C6H12
        self.n_occ = self.n_e//2                    # Two spins per spatial orbital

        self.carbon, self.hydrogen = self.chair()

    # The hydrogen index is 0 for H_j+ and 1 for H_j-.
    def chair(self):
        sites = np.arange(self.n_C)
        theta = sites*np.pi/3
        radius = 2*np.sqrt(2)*self.d_CC/3
        C = np.column_stack((radius*np.cos(theta), radius*np.sin(theta),
                             (-1.0)**sites*self.d_CC/6))

        hydrogen = np.empty((self.n_C, 2, 3))
        for j in sites:
            b_minus = (C[(j-1) % self.n_C] - C[j])/self.d_CC
            b_plus = (C[(j+1) % self.n_C] - C[j])/self.d_CC

            # Resolve the two C-H directions along and normal to the C-C bond plane.
            normal = np.cross(b_minus, b_plus)
            normal /= np.linalg.norm(normal)
            midpoint = -(b_minus + b_plus)/2
            offset = np.sqrt(2/3)*normal
            hydrogen[j, 0] = C[j] + self.d_CH*(midpoint + offset)
            hydrogen[j, 1] = C[j] + self.d_CH*(midpoint - offset)
        return C, hydrogen

    # Check six distinct C-C bonds, twelve C-H bonds and six angles at each carbon.
    def check_geometry(self):
        C = self.carbon
        cc_lengths, ch_lengths, cosines = [], [], []
        for j in range(self.n_C):
            neighbors = [C[(j-1) % self.n_C], C[(j+1) % self.n_C],
                         self.hydrogen[j, 0], self.hydrogen[j, 1]]
            bonds = np.array(neighbors) - C[j]
            lengths = np.linalg.norm(bonds, axis=1)
            cc_lengths.append(lengths[1])       # Count only the forward ring bond
            ch_lengths.extend(lengths[2:])
            directions = bonds/lengths[:, None]
            dot_products = directions @ directions.T
            cosines.extend(dot_products[np.triu_indices(4, k=1)])

        rows = []
        for name, values, target in [('C-C length (Angstrom)', cc_lengths, self.d_CC),
                                     ('C-H length (Angstrom)', ch_lengths, self.d_CH),
                                     ('Bond angle cosine', cosines, -1/3)]:
            error = np.max(np.abs(np.asarray(values) - target))
            rows.append([name, len(values), target, min(values), max(values), error])
        return pd.DataFrame(rows, columns=['Quantity', 'Count', 'Target', 'Min',
                                           'Max', 'Max abs. error'])

    # Construct H from the on-site terms and the 18 bonded pairs.
    def build(self, rotation=None):
        C, hydrogen = self.carbon, self.hydrogen
        if rotation is not None:
            C = C @ rotation.T
            hydrogen = hydrogen @ rotation.T
        onsite_C = [self.e_s, self.e_p, self.e_p, self.e_p]
        H = np.diag(onsite_C*self.n_C + [self.e_H]*self.n_H)
        for j in range(self.n_C):
            k = (j+1) % self.n_C
            row = slice(4*j, 4*j+4)
            col = slice(4*k, 4*k+4)
            bond = C[k] - C[j]
            d = np.linalg.norm(bond)
            block = Hbuild(bond/d, d)
            H[row, col] = block
            H[col, row] = block.T

            # Each hydrogen contributes only the s column of its bond block.
            for a in range(2):
                h = 4*self.n_C + 2*j + a    # Hydrogen basis index
                bond = hydrogen[j, a] - C[j]
                d = np.linalg.norm(bond)
                column = Hbuild(bond/d, d)[:, 0]
                H[row, h] = column
                H[h, row] = column
        return H


# Rotation (radians) about an axis.
def rotation_matrix(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis/np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*K + (1 - np.cos(angle))*(K @ K)


# Horizontal molecular levels
def Level_plots(Energy, n_occ):
    orbital = np.arange(1, len(Energy)+1)
    homo, lumo = Energy[n_occ-1], Energy[n_occ]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for numbers, levels, color, label in [
            (orbital[:n_occ], Energy[:n_occ], 'tab:blue', 'Occupied'),
            (orbital[n_occ:], Energy[n_occ:], 'tab:orange', 'Unoccupied')]:
        ax.hlines(levels, numbers-0.42, numbers+0.42, color=color,
                  linewidth=2.5, label=label)
    ax.axhspan(homo, lumo, color='gray', alpha=0.10)
    x = n_occ + 0.5
    ax.annotate('', xy=(x, lumo), xytext=(x, homo),
                arrowprops={'arrowstyle': '<->', 'color': '0.25'})
    ax.text(x+1, (homo+lumo)/2, f'Gap = {lumo-homo:.4f} eV', va='center')
    ax.set(xlim=(0, len(Energy)+1), xticks=[1, 6, 12, 18, 24, 30, 36],
           xlabel='Molecular-orbital level', ylabel='Energy (eV)',
           title='Cyclohexane molecular orbital energies')
    ax.legend(loc='lower right')
    fig.savefig(OUTPUT_DIR/'Final_P1_levels.png', dpi=600)
    plt.show()
    plt.close(fig)


def Problem_1():
    mol = Cyclohexane()

    # Part (b)
    print('\nProblem 1(b) - Geometry and hopping integrals')
    geometry_df = mol.check_geometry()
    print(geometry_df.to_string(index=False))
    if not (geometry_df['Max abs. error'] <= tol).all():
        raise ValueError('Bond geometry check failed.')
    Vss_CH, Vsp_CH, _, _ = calcV(mol.d_CH)
    hopping_df = pd.DataFrame({'Integral': ['Vss_sig', 'Vsp_sig', 'Vpp_sig', 'Vpp_pi'],
                               'C-C (eV)': calcV(mol.d_CC),
                               'C-H (eV)': [Vss_CH, Vsp_CH, np.nan, np.nan]})
    print(hopping_df.to_string(index=False, na_rep='--'))
    H = mol.build()
    print(f'Basis dimension = {len(H)}, electrons = {mol.n_e}, occupied orbitals = {mol.n_occ}')

    # Part (c)
    print('\nProblem 1(c) - Molecular orbital levels')
    Energy, herm_error = solve(H)
    occupations = np.zeros(len(Energy), dtype=int)
    occupations[:mol.n_occ] = 2
    E_df = pd.DataFrame({'Orbital': np.arange(1, len(Energy)+1),
                         'Energy (eV)': Energy, 'Electrons': occupations})
    print(E_df.to_string(index=False))
    homo, lumo = Energy[mol.n_occ-1], Energy[mol.n_occ]
    print(f'HOMO (orbital {mol.n_occ}) = {homo:.6f} eV')
    print(f'LUMO (orbital {mol.n_occ+1}) = {lumo:.6f} eV')
    print(f'HOMO-LUMO gap = {lumo-homo:.6f} eV')
    print(f'Maximum Hermiticity error = {herm_error:.3e} eV')
    trace_error = abs(Energy.sum() - np.trace(H))
    print(f'Sum of 36 levels = {Energy.sum():.6f} eV, trace(H) = {np.trace(H):.6f} eV')
    print(f'Trace error = {trace_error:.3e} eV')
    if not trace_error <= tol:
        raise ValueError('Trace check failed.')

    # Part (d)
    print('\nProblem 1(d) - Rotation by 1 rad about (1, 2, 3)/sqrt(14)')
    Q = rotation_matrix([1, 2, 3], 1)
    E_rot, herm_rot = solve(mol.build(rotation=Q))
    rot_error = np.max(np.abs(E_rot - Energy))
    print(f'Rotated Hermiticity error = {herm_rot:.3e} eV')
    print(f'Maximum change in orbital energy = {rot_error:.3e} eV')

    if not rot_error <= tol:
        raise ValueError('Rotation check failed.')
    Level_plots(Energy, mol.n_occ)


# Problem 2 - Electron filling, density of states and occupied-band current


class PeriodicChain:
    def __init__(self):
        self.a = 3.00          # Angstrom
        self.t = -1.00         # eV
        self.nu = 1.0          # Electrons per site, including spin
        self.delta_k = 0.0200  # Angstrom^-1
        self.k_F = np.pi*self.nu/(2*self.a)

    def velocity(self, k):
        return -2*self.t*self.a*np.sin(k*self.a)/hbar*1e-10  # m/s

    def analytical_current(self):
        return (4*e*self.t/(np.pi*hbar)
                * np.sin(self.k_F*self.a)*np.sin(self.delta_k*self.a))

    def midpoint_current(self, points):
        step = 2*self.k_F/points
        k = -self.k_F + (np.arange(points)+0.5)*step
        velocity = self.velocity(k + self.delta_k)
        return -e/np.pi*np.sum(velocity)*step*1e10  # dk -> m^-1


def Problem_2():
    # Parts (a) and (b)
    n_s = 1e14 / 1e16                           # cm^-2 to Angstrom^-2
    k_F = np.sqrt(2*np.pi*n_s)
    E_F = hm*k_F**2/2                          # eV
    dos = 1/(np.pi*hm)                         # Both spins, per eV per Angstrom^2
    integrated_density = dos*E_F
    np.testing.assert_allclose(integrated_density, n_s, rtol=1e-12, atol=0)
    print('\nProblem 2(a,b) - Two-dimensional electron gas')
    print(f'k_F = {k_F:.6f} Angstrom^-1, E_F = {E_F:.6f} eV')
    print(f'DOS = {dos:.7f} eV^-1 Angstrom^-2, mean energy = {E_F/2:.6f} eV')
    print(f'Integrated density = {integrated_density:.6g} Angstrom^-2')

    # Part (c)
    chain = PeriodicChain()
    exact = chain.analytical_current()
    print('\nProblem 2(c) - Half-filled chain')
    print(f'k_F = {chain.k_F:.6f} Angstrom^-1, analytical I = {exact*1e6:.9f} uA')
    rows = []
    for points in (1000, 2000, 4000):
        numerical = chain.midpoint_current(points)
        rows.append([points, numerical*1e6, abs(numerical-exact)*1e6])
    current_df = pd.DataFrame(rows, columns=['Midpoints', 'Current (uA)', 'Absolute error (uA)'])
    print(current_df.to_string(index=False, formatters={'Current (uA)': '{:.9f}'.format}))


# Problem 3 - Silicon bands in the ten-orbital Harrison model

class Silicon:
    def __init__(self):
        d = 2.35                            # A-to-B bond length in Angstrom
        self.a = 4*d/np.sqrt(3)
        self.e_s, self.e_p, self.e_star = -14.79, -7.59, -3.21
        self.onsite = np.diag([self.e_s, self.e_p, self.e_p, self.e_p, self.e_star])
        self.lam = 0.044/1.5
        self.hopping = calcV(d)
        self.delta = (self.a/4)*np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        # Extend the 4 x 4 bond block in the order (s, px, py, pz, s*).
        self.bonds = []
        for bond in self.delta:
            u = bond/d
            h = np.zeros((5, 5))
            h[:4, :4] = Hbuild(u, d)
            h[4, 1:4] = 2.94*u             # Fitted s*-p hopping in eV
            h[1:4, 4] = -h[4, 1:4]
            self.bonds.append(h)

    def build(self, k):
        # Each of the four bonds contributes its Bloch phase
        T = np.zeros((5, 5), dtype=complex)
        for bond, h in zip(self.delta, self.bonds):
            T += h*np.exp(1j*np.dot(k, bond))
        return np.block([[self.onsite, T], [T.conj().T, self.onsite]])

    def analytical_solve(self):
        Vss, _, Vpp_sig, Vpp_pi = self.hopping
        t_s, t_p = 4*Vss, (4/3)*(Vpp_sig + 2*Vpp_pi)
        levels = [self.e_s+t_s, self.e_s-t_s, self.e_p-t_p, self.e_p+t_p, self.e_star]
        return np.sort(np.repeat(levels, [1, 1, 3, 3, 2]))

    def path_energies(self, s):
        k = (2*np.pi/self.a)*np.array([s, 0, 0])      # Gamma to X along [100]
        energies, _ = solve(self.build(k))
        return energies

    def build_SOC(self, H_gamma):
        # Spin order: up, down for each spatial orbital
        Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
        Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
        Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
        pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        H20 = np.kron(H_gamma, np.eye(2))
        for L, sigma in zip([Lx, Ly, Lz], pauli):
            L10 = np.zeros((10, 10), dtype=complex)
            L10[1:4, 1:4] = L                        # A-site p orbitals
            L10[6:9, 6:9] = L                        # B-site p orbitals
            H20 += (self.lam/2)*np.kron(L10, sigma)
        return H20


def Band_plots(s, shifted, s_min, gap):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    valence = ax.plot(s, shifted[:, :4], color='tab:blue')
    conduction = ax.plot(s, shifted[:, 4:], color='tab:orange')
    minimum = ax.scatter(s_min, gap, color='black', zorder=3)
    ax.axhline(0, color='0.5', ls='--', lw=0.8)
    ax.set(xlim=(0, 1), xlabel=r'Path coordinate $s$,  $\mathbf{k}=(2\pi/a)(s,0,0)$',
           ylabel=r'$E_n(\mathbf{k})-E_4(\Gamma)$ (eV)', title='Diamond silicon along [100]')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], [r'$\Gamma$', '0.25', '0.50', '0.75', 'X'])
    ax.legend([valence[0], conduction[0], minimum], ['Bands 1–4', 'Bands 5–10', 'Band 5 minimum'])
    fig.savefig(OUTPUT_DIR/'Final_P3_bands.png', dpi=600)
    plt.show()
    plt.close(fig)


# Refine each sampled fifth-band valley and include the exact path endpoints.
def fifth_minimum(si, s, bands):
    E5 = bands[:, 4]
    candidates = [(E5[0], s[0]), (E5[-1], s[-1])]
    valleys = np.where((E5[1:-1] <= E5[:-2]) & (E5[1:-1] <= E5[2:]))[0] + 1
    # Also search the interval beside the lowest sampled point if it is an endpoint.
    for i in np.unique(np.append(valleys, np.argmin(E5))):
        bounds = (s[max(0, i-1)], s[min(len(s)-1, i+1)])
        result = minimize_scalar(lambda x: si.path_energies(x)[4], bounds=bounds,
                                 method='bounded', options={'xatol': 1e-12})
        if not result.success:
            raise RuntimeError(result.message)
        candidates.append((result.fun, result.x))
    E_min, s_min = min(candidates)
    return s_min, E_min


def Problem_3():
    si = Silicon()

    print(f'\nProblem 3(a) - Primitive-cell volume = {si.a**3/4:.6f} Angstrom^3')

    # Part (b)
    H_gamma = si.build(np.zeros(3))
    gamma, _ = solve(H_gamma)
    exact = si.analytical_solve()
    np.testing.assert_allclose(gamma, exact, rtol=0, atol=tol)
    gamma_df = pd.DataFrame({'Band': np.arange(1, 11), 'Numerical (eV)': gamma, 'Analytical (eV)': exact})
    print('\n(b) Gamma energies\n' + gamma_df.to_string(index=False, float_format='{:.5f}'.format))
    print(f'Maximum analytical error = {np.max(np.abs(gamma-exact)):.2e} eV')

    # Part (c)
    s = np.linspace(0, 1, 801)
    bands = np.array([si.path_energies(x) for x in s])
    s_min, E_min = fifth_minimum(si, s, bands)
    E_v = gamma[3]                                    # E4(Gamma) sets the plot zero
    gap = E_min - E_v
    print(f'\n(c) {len(s)} path points, minimizer xatol = 1e-12, E4(Gamma) = {E_v:.6f} eV')
    print(f'Minimum at k = (2*pi/a)({s_min:.6f}, 0, 0), E5 = {E_min:.6f} eV')
    print(f'Signed path gap = {gap:.6f} eV, direct Gamma gap = {gamma[4]-E_v:.6f} eV')

    # Part (d). Select the six p-derived valence states at Gamma.
    spin_levels, _ = solve(si.build_SOC(H_gamma))
    p_levels = spin_levels[2:8]
    expected = exact[3] + si.lam*np.array([-1, 0.5])
    np.testing.assert_allclose(p_levels, np.repeat(expected, [2, 4]), rtol=0, atol=tol)
    groups = [p_levels[np.abs(p_levels-energy) <= tol] for energy in expected]
    soc_df = pd.DataFrame({'j': ['1/2', '3/2'], 'Degeneracy': [len(g) for g in groups],
                           'Numerical (eV)': [g.mean() for g in groups], 'Analytical (eV)': expected})
    print('\n(d) Valence levels at Gamma with spin\n' + soc_df.to_string(index=False))
    print(f'Valence-edge splitting = {1000*(p_levels[-1]-p_levels[0]):.3f} meV')

    Band_plots(s, bands-E_v, s_min, gap)
    return s_min, gap, gamma[4]-E_v


# Problem 4 - Local empirical pseudopotential for silicon
class SiliconEPM:
    def __init__(self, cutoff):
        self.a = 5.43             # Silicon lattice constant in Angstrom
        Ry = 13.605693122994      # eV per Rydberg

        # Generate the fixed basis in lexicographic (h, k, l) order.
        limit = int(np.sqrt(cutoff))
        integers = range(-limit, limit+1)
        self.g = np.array([(h, k, l) for h in integers for k in integers for l in integers
                           if h%2 == k%2 == l%2 and h*h+k*k+l*l <= cutoff])

        # Look up the form factor for each integer transfer shell.
        q = self.g[:, None, :] - self.g[None, :, :]
        shell = np.sum(q*q, axis=2)
        phase = (np.pi/4)*np.sum(q, axis=2)   # (2*pi/a)*q dotted with tau
        VS = np.zeros(shell.shape)
        for m, value in [(3, -0.21), (8, 0.04), (11, 0.08)]:
            VS[shell == m] = value*Ry
        self.V = VS*np.cos(phase)

    def build(self, k, V0=0.0):
        # k is in reduced coordinates, in units of 2*pi/a.
        kinetic = (hm/2)*(2*np.pi/self.a)**2*np.sum((self.g+k)**2, axis=1)
        return self.V + np.diag(kinetic + V0)

    def path_energies(self, s):
        # Gamma to X along [100]
        Energy, _ = solve(self.build([s, 0, 0]))
        return Energy[:8]

    def shift_check(self, k, V0):
        # Part (c). Test the shift on the full eigensystem.
        (E, C), _ = solve(self.build(k), vectors=True)
        H_shift = self.build(k, V0)
        E_shift, _ = solve(H_shift)
        shifts = E_shift-E
        shift_error = np.max(np.abs(shifts-V0))
        gap_error = np.ptp(shifts)    # Largest change in any pairwise separation
        residual = np.max(np.linalg.norm(H_shift@C - C*(E+V0), axis=0))
        np.testing.assert_allclose([shift_error, gap_error, residual], 0, rtol=0, atol=tol)
        return shift_error, gap_error, residual


def Problem_4(tb_result):
    s = np.linspace(0, 1, 121)
    k_test = np.array([0.3, 0.2, 0.1])
    rows, checks = [], []
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    for cutoff, color, style in [(11, 'tab:blue', '-'), (19, 'tab:orange', '--'),
                                 (27, 'tab:green', ':')]:
        # (b) Use the fourth Gamma energy as the zero for this cutoff.
        si = SiliconEPM(cutoff)
        Energy = np.array([si.path_energies(x) for x in s])
        shifted = Energy-Energy[0, 3]         # Row 0 is Gamma, column 3 is band 4
        s_min, E_min = fifth_minimum(si, s, Energy)
        gap = E_min-Energy[0, 3]
        rows.append([cutoff, len(si.g), s_min, gap, shifted[0, 4]])
        # Overlay eight bands per cutoff and mark each refined minimum.
        lines = ax.plot(s, shifted, color=color, ls=style)
        lines[0].set_label(f'$g_c={cutoff}$')
        ax.plot(s_min, gap, 'o', color=color, ms=4, clip_on=False)
        checks.append([cutoff, *si.shift_check(k_test, 2.30)])

    gap_df = pd.DataFrame(rows, columns=['Cutoff', 'Basis size', 's_min', 'Path gap (eV)', 'Gamma gap (eV)'])
    print('\nProblem 4(b) - Silicon along Gamma-X\n' + gap_df.to_string(index=False))
    ax.axhline(0, color='0.5', ls='--', lw=0.8)
    ax.set(xlim=(0, 1), xlabel=r'Path coordinate $s$,  $\mathbf{k}=(2\pi/a)(s,0,0)$',
           ylabel=r'$E_n(\mathbf{k})-E_4(\Gamma)$ (eV)', title='Silicon bands at three plane-wave cutoffs')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], [r'$\Gamma$', '0.25', '0.50', '0.75', 'X'])
    ax.legend()
    fig.savefig(OUTPUT_DIR/'Final_P4_bands.png', dpi=600)
    plt.show()
    plt.close(fig)

    check_df = pd.DataFrame(checks, columns=['Cutoff', 'Shift error (eV)', 'Gap error (eV)', 'Max residual (eV)'])
    print(f'\n(c) V0 = 2.30 eV at k = (2*pi/a){k_test}\n' + check_df.to_string(index=False))

    # Part (d)
    changes = gap_df.set_index('Cutoff')[['Path gap (eV)', 'Gamma gap (eV)']].diff().dropna()
    print('\n(d) Gap change from previous cutoff (eV)\n' + changes.to_string())
    comparison = pd.DataFrame([tb_result, rows[-1][2:]], index=['Problem 3', 'Problem 4 (27)'],
                              columns=['s_min', 'Path gap (eV)', 'Gamma gap (eV)'])
    print(comparison.to_string())


# Problem 5 - Band mixing and dielectric response
class TwoBand:
    def __init__(self):
        self.delta = 2.00       # Separation at q = 0 in eV
        self.P = 8.00           # Band-mixing parameter in eV Angstrom
        self.alpha = hm/2       # eV Angstrom^2
        mixing = self.P**2/self.delta
        self.coeff = np.array([self.alpha-mixing, self.alpha+mixing])  # q^2 coefficients

    def energies(self, q):
        # Build H in the (conduction, valence) basis and add the common kinetic energy.
        H = np.array([[self.delta/2, self.P*q], [self.P*q, -self.delta/2]])
        H += self.alpha*q**2*np.eye(2)
        levels, _ = solve(H)    # Sorted energies are (valence, conduction)
        return levels


def Problem_5():
    # Part (a)
    band = TwoBand()
    steps = (0.002, 0.001, 0.0005)   # Inverse Angstrom
    masses = [hm/(2*band.coeff)]     # Analytical valence and conduction masses
    E_zero = band.energies(0.0)
    for dq in steps:
        # Estimate the curvature from the exact levels on both sides of q = 0.
        curvature = (band.energies(dq) - 2*E_zero + band.energies(-dq))/dq**2
        masses.append(hm/curvature)
    masses = np.array(masses)
    mass_df = pd.DataFrame({
        'Method': ['Analytical'] + ['Central difference']*len(steps),
        'dq (1/Angstrom)': [np.nan, *steps], 'm_c/m_e': masses[:, 1],
        'm_v/m_e': masses[:, 0], 'm_h/m_e': -masses[:, 0],
        'Max relative error': np.max(np.abs(masses/masses[0] - 1), axis=1)})
    print('\nProblem 5(a) - Effective masses at q = 0')
    print(mass_df.to_string(index=False, na_rep='--'))
    print(f'Expansion scale delta/(2P) = {band.delta/(2*band.P):g} Angstrom^-1')

    # Plot energies relative to the midpoint at q = 0.
    q = np.linspace(-0.12, 0.12, 241)
    exact = np.array([band.energies(x) for x in q])
    edges = np.array([-band.delta/2, band.delta/2])
    quadratic = edges + q[:, None]**2*band.coeff
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for i, name, color in [(0, 'Valence', 'tab:blue'), (1, 'Conduction', 'tab:orange')]:
        ax.plot(q, exact[:, i], color=color, label=f'{name}, exact')
        ax.plot(q, quadratic[:, i], '--', color=color, label=f'{name}, quadratic')
    ax.set(xlim=(q[0], q[-1]), xlabel=r'$q$ ($\mathrm{\AA}^{-1}$)',
           ylabel='Energy relative to midgap (eV)', title='Two-band mixing near q = 0')
    ax.legend()
    fig.savefig(OUTPUT_DIR/'Final_P5_bands.png', dpi=600)
    plt.show()
    plt.close(fig)

    # Part (b)
    epsilon_r = 4.0 + 3.0j
    photon_energy = 2.00         # eV
    c = 299792458.0              # m/s
    omega = photon_energy/hbar   # rad/s, using hbar in eV s
    N = np.sqrt(epsilon_r)
    n, kappa = N.real, N.imag
    R = abs((1-N)/(1+N))**2      # Reflected intensity fraction at normal incidence
    alpha_abs = 2*omega*kappa/c
    print('\nProblem 5(b) - Linear optics at 2.00 eV')
    print(f'n = {n:.6g}, kappa = {kappa:.6g}, R = {R:.6g}')
    print(f'Intensity absorption coefficient = {alpha_abs:.6g} m^-1')
    print(f'1/e intensity penetration depth = {1e9/alpha_abs:.6g} nm')

    # Part (c)
    eps0 = 8.8541878128e-12     # F/m
    chi = 100e-12               # m/V
    E0 = 1.0e7                  # V/m
    directions = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    ex, ey, ez = directions.T
    amplitude = eps0*chi*E0**2*np.column_stack((ey*ez, ez*ex, ex*ey))
    polar_df = pd.DataFrame(amplitude, index=['[100]', '[110]', '[111]'],
                            columns=['Px', 'Py', 'Pz'])
    print('\nProblem 5(c) - DC vector and peak 2*omega vector (each in C/m^2)')
    print(polar_df.to_string())
    d14 = chi/2
    print(f'd14 = {d14*1e12:g} pm/V')

    # Fit the [110] z component over one period of the fundamental.
    phase = np.linspace(0, 2*np.pi, 401, endpoint=False)   # omega*t
    field = E0*np.cos(phase)[:, None]*directions[1]
    Pz = 2*eps0*chi*field[:, 0]*field[:, 1]   # zxy and zyx terms
    basis = np.column_stack((np.ones_like(phase), np.cos(2*phase), np.sin(2*phase)))
    fit = np.linalg.lstsq(basis, Pz, rcond=None)[0]
    expected = amplitude[1, 2]                 # Analytical [110] z component
    np.testing.assert_allclose(fit, [expected, expected, 0], rtol=0, atol=tol*abs(expected))
    print(f'[110] Pz fit (C/m^2): DC = {fit[0]:.6g}, cos(2wt) = {fit[1]:.6g}, '
          f'sin(2wt) = {fit[2]:.3e}')



Problem_1()
Problem_2()
p3_result = Problem_3()
Problem_4(p3_result)
Problem_5()
