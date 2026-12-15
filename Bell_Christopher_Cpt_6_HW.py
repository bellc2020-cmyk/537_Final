#Chapter 6 Homework
#PHYS 537
#Christopher Bell

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


np.set_printoptions(precision=6)
pd.options.display.float_format = '{:.6g}'.format
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

Ry = 13.605693122994       #One rydberg in eV
hm = 3.80998211615486     #hbar^2/(2m) in eV Angstrom^2
tol = 1e-8               #Zero-gap classification tolerance in eV

#Generates reciprocal vectors with all even or all odd components
def reciprocal_vectors(limit=7):
    g = []
    for h in range(-limit, limit + 1):
        for k in range(-limit, limit + 1):
            for l in range(-limit, limit + 1):
                if (h - k) % 2 == 0 and (h - l) % 2 == 0:
                    g.append([h, k, l])
    return np.array(g)

g_all = reciprocal_vectors()

Gamma = np.array([0.0, 0.0, 0.0])
X = np.array([1.0, 0.0, 0.0])
L = np.array([0.5, 0.5, 0.5])
U = np.array([1.0, 0.25, 0.25])
K = np.array([0.75, 0.75, 0.0])


#Builds the full plane-wave Hamiltonian at dimensionless k
def build(k, a, vs, va, cutoff=21, V0=0.0, sign=1):
    k = np.asarray(k, dtype=float)
    norm2 = np.sum((g_all + k)**2, axis=1)
    keep = norm2 <= cutoff + 1e-10
    g = g_all[keep]

    dq = g[:, None, :] - g[None, :, :]
    shell = np.sum(dq*dq, axis=2)
    phase = (np.pi/4)*np.sum(dq, axis=2)

    VS = np.zeros(shell.shape)
    VA = np.zeros(shell.shape)
    for s, value in zip([3, 8, 11], vs):
        VS[shell == s] = value
    for s, value in zip([3, 4, 11], va):
        VA[shell == s] = value

    #Convert potential from Ry to eV
    H = Ry*(VS*np.cos(phase) + 1j*sign*VA*np.sin(phase))
    kinetic = hm*(2*np.pi/a)**2*norm2[keep]
    H[np.diag_indices_from(H)] += kinetic + V0
    return H


#Returns sorted eigenvalues
def solve(H):
    Energy = np.linalg.eigvalsh(H)
    return Energy


#Problem 1 - Structure factors and the energy zero

#GaAs values from parameter table
a_gaas = 5.64
vs_gaas = (-0.23, 0.01, 0.06)
va_gaas = (0.07, 0.05, 0.01)


#Checks every member of one reciprocal shell
def extinction(shell, symmetric=True):
    q = g_all[np.sum(g_all*g_all, axis=1) == shell]
    phase = (np.pi/4)*np.sum(q, axis=1)
    factor = np.cos(phase) if symmetric else np.sin(phase)
    return len(q), np.max(np.abs(factor))


#Checks the full GaAs spectrum
def verify_1():
    rng = np.random.default_rng(123)
    random_k = rng.uniform(-0.5, 0.5, size=3)
    points = [('Gamma', Gamma), ('X', X), ('L', L),
              ('Random', random_k)]
    results = []

    for name, k in points:
        H = build(k, a_gaas, vs_gaas, va_gaas)
        H_shift = build(k, a_gaas, vs_gaas, va_gaas, V0=2.0)
        H_swap = build(k, a_gaas, vs_gaas, va_gaas, sign=-1)
        E = solve(H)
        E_shift = solve(H_shift)
        E_swap = solve(H_swap)

        #The range of the shifts is the maximum error over all pairwise gaps
        shifts = E_shift - E
        results.append({
            'Point': name, 'kx': k[0], 'ky': k[1], 'kz': k[2],
            'Shift error (eV)': np.max(np.abs(shifts - 2.0)),
            'Gap error (eV)': np.ptp(shifts),
            'Sign Error': np.max(np.abs(E_swap - E))})

    check_df = pd.DataFrame(results)
    print('\nGaAs verification: random seed = 123')
    print(check_df)

def Problem_1():
    print('\nProblem 1 - Structure factors and the energy zero')

    #Part b
    q = np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0], [3, 1, 1]])
    phase = (np.pi/4)*np.sum(q, axis=1)
    structure_df = pd.DataFrame({
        'Vector': ['(111)', '(200)', '(220)', '(311)'],
        'q squared': np.sum(q*q, axis=1),
        'Cosine': np.cos(phase), 'Sine': np.sin(phase)})
    print(structure_df)

    for shell, symmetric in [(4, True), (8, False)]:
        count, error = extinction(shell, symmetric)
        factor = 'cosine' if symmetric else 'sine'
        print(f'Shell {shell}: {count} vectors; '
              f'maximum |{factor}| = {error:.6g}')

    #Parts c, d
    verify_1()


#Problem 2 - The entire Cohen-Bergstresser band atlas


materials = [
    ('Si', 5.43, (-0.21, 0.04, 0.08), (0, 0, 0)),
    ('Ge', 5.66, (-0.23, 0.01, 0.06), (0, 0, 0)),
    ('alpha-Sn', 6.49, (-0.20, 0.00, 0.04), (0, 0, 0)),
    ('GaP', 5.44, (-0.22, 0.03, 0.07), (0.12, 0.07, 0.02)),
    ('GaAs', 5.64, (-0.23, 0.01, 0.06), (0.07, 0.05, 0.01)),
    ('AlSb', 6.13, (-0.21, 0.02, 0.06), (0.06, 0.04, 0.02)),
    ('InP', 5.86, (-0.23, 0.01, 0.06), (0.07, 0.05, 0.01)),
    ('GaSb', 6.12, (-0.22, 0.00, 0.05), (0.06, 0.05, 0.01)),
    ('InAs', 6.04, (-0.22, 0.00, 0.05), (0.08, 0.05, 0.03)),
    ('InSb', 6.48, (-0.20, 0.00, 0.04), (0.06, 0.05, 0.01)),
    ('ZnS', 5.41, (-0.22, 0.03, 0.07), (0.24, 0.14, 0.04)),
    ('ZnSe', 5.65, (-0.23, 0.01, 0.06), (0.18, 0.12, 0.03)),
    ('ZnTe', 6.07, (-0.22, 0.00, 0.05), (0.13, 0.10, 0.01)),
    ('CdTe', 6.41, (-0.20, 0.00, 0.04), (0.15, 0.09, 0.04))]


#Builds four segments
def k_path(intervals=160):
    points = [(L, Gamma), (Gamma, X), (X, U), (K, Gamma)]
    k, x, segments = [], [], []
    ticks = [0.0]
    distance = 0.0

    for start, end in points:
        first = len(k)
        length = np.linalg.norm(end - start)
        for t in np.linspace(0, 1, intervals + 1):
            k.append((1 - t)*start + t*end)
            x.append(distance + t*length)
        segments.append(slice(first, len(k)))
        distance += length
        ticks.append(distance)

    return np.array(k), np.array(x), ticks, segments


#Calculates the four occupied and six lowest empty spatial bands
def band_calc(k, a, vs, va, cutoff=21):
    Energy = np.array([solve(build(q, a, vs, va, cutoff))[:10] for q in k])
    return Energy


#Finds path extrema and distinguishes contact from a negative overlap
def gap_calc(k, Energy):
    v_index = np.argmax(Energy[:, 3])
    c_index = np.argmin(Energy[:, 4])
    E_v = Energy[v_index, 3]
    E_c = Energy[c_index, 4]
    raw_gap = E_c - E_v

    if abs(raw_gap) <= tol:
        gap, kind = 0.0, 'Zero-gap contact'
    elif raw_gap < 0:
        gap, kind = raw_gap, 'Band overlap'
    else:
        gap = raw_gap
        same_k = np.linalg.norm(k[v_index] - k[c_index]) < 1e-10
        kind = 'Direct' if same_k else 'Indirect'

    cbm = k[c_index]
    location = 'Interior'
    for name, point in [('Gamma', Gamma), ('X', X), ('L', L),
                        ('U', U), ('K', K)]:
        if np.linalg.norm(cbm - point) < 1e-10:
            location = name
            break
    if location == 'Interior' and np.linalg.norm(cbm[1:]) < 1e-10:
        location = 'Delta'

    return E_v, E_c, raw_gap, gap, kind, location, cbm


#Plots each segment separately so no line connects U to K
def Band_plots(name, x, ticks, segments, Energy, E_v, gap):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    for band in range(10):
        if band < 4:
            color = 'tab:blue'
            label = 'Occupied' if band == 0 else None
        else:
            color = 'tab:orange'
            label = 'Unoccupied' if band == 4 else None

        for i, segment in enumerate(segments):
            ax.plot(x[segment], Energy[segment, band] - E_v,
                    color=color, label=label if i == 0 else None)

    for tick in ticks:
        ax.axvline(tick, color='gray', linewidth=0.5)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xticks(ticks)
    ax.set_xticklabels(['L', 'Gamma', 'X', 'U | K', 'Gamma'])
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel('Wavevector path (dimensionless distance)')
    ax.set_ylabel('Energy relative to path VBM (eV)')
    ax.set_title(f'{name} Bands; path gap = {gap:.6g} eV')
    ax.legend()
    fig.savefig(f'HW6P2_{name}.png', dpi=600)
    plt.show()
    plt.close(fig)


def Problem_2():
    print('\nProblem 2 - Cohen-Bergstresser atlas')
    k, x, ticks, segments = k_path(160)
    k_40, _, _, _ = k_path(40)
    results, mesh_results, cutoff_results = [], [], []

    for name, a, vs, va in materials:
        print(f'\nCalculating {name}')

        #Parts a-c - Full Hamiltonians and dense-path gaps
        Energy = band_calc(k, a, vs, va)
        E_v, E_c, raw_gap, gap, kind, location, cbm = gap_calc(k, Energy)
        E_Gamma = solve(build(Gamma, a, vs, va))
        gamma_gap = E_Gamma[4] - E_Gamma[3]

        results.append({
            'Material': name, 'Path gap (eV)': gap,
            'Raw gap (eV)': raw_gap, 'Type': kind, 'CBM': location,
            'CBM kx': cbm[0], 'CBM ky': cbm[1], 'CBM kz': cbm[2],
            'Gamma gap (eV)': gamma_gap})

        Band_plots(name, x, ticks, segments, Energy, E_v, gap)

        #Part d - Repeat the 40-interval path at both cutoffs
        coarse_gaps = []
        for cutoff in [21, 27]:
            Energy_40 = band_calc(k_40, a, vs, va, cutoff)
            _, _, _, gap_40, kind_40, location_40, cbm_40 = gap_calc(k_40, Energy_40)
            coarse_gaps.append(gap_40)
        mesh_results.append({
            'Material': name, '160 intervals, C21 (eV)': gap,
            '40 intervals, C21 (eV)': coarse_gaps[0],
            '40 intervals, C27 (eV)': coarse_gaps[1],
            'Sampling change at C21 (eV)': coarse_gaps[0] - gap})

        #These are direct separations at each point, not the path gap
        for point, q in [('Gamma', Gamma), ('X', X), ('L', L)]:
            E_21 = solve(build(q, a, vs, va, cutoff=21))
            E_27 = solve(build(q, a, vs, va, cutoff=27))
            D_21 = E_21[4] - E_21[3]
            D_27 = E_27[4] - E_27[3]
            cutoff_results.append({
                'Material': name, 'Point': point,
                'D21 (eV)': D_21, 'D27 (eV)': D_27,
                'Change (eV)': D_27 - D_21,
                'Absolute change (eV)': abs(D_27 - D_21)})

    gap_df = pd.DataFrame(results)
    mesh_df = pd.DataFrame(mesh_results)
    cutoff_df = pd.DataFrame(cutoff_results)
    print('\n160-interval results; cutoff = 21')
    print(gap_df)
    print('\n40-interval results at cutoffs 21 and 27')
    print(mesh_df)
    print('\nDirect-separation cutoff checks: D = E5 - E4')
    print(cutoff_df.to_string(index=False))
    print('Largest absolute cutoff change (eV):',
          cutoff_df['Absolute change (eV)'].max())

    gap_df.to_csv('HW6P2_gaps.csv', index=False)
    cutoff_df.to_csv('HW6P2_cutoffs.csv', index=False)


Problem_1()
Problem_2()