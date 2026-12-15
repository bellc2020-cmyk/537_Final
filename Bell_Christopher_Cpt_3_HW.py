#Chapter 2 Homework
#PHYS 537
#Christopher Bell

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.optimize import minimize_scalar
import pandas as pd
import seaborn


pd.options.display.float_format = '{:.6g}'.format
np.set_printoptions(precision=6)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# Problem 1 - Two-site LCAO with finite overlap

e_s = -5.34
h = -1.80


#Solves generalized eigenvalue problem and confirms normalized eigenvectors

def solve(s):
    H = np.array([[e_s, h], [h, e_s]])
    S = np.array([[1, s], [s, 1]])
    e, c = sp.linalg.eigh(H, S) #returns normalized eigenvectors 
    if s == 0.18 or s==0:   #dont bother while looping through for plots
        norm_verify = c.T @ S @ c
        print('Normalization: \n', norm_verify) #prints identity matrix if normalized
    return e, c


#Calculates exact, s = 0.18, and approximated s = 0 energies. Calcuates shift
def compare(s):
    e_ex, c_ex = solve(s)
    e_ap, c_ap = solve(0)
    E_pl = (e_s + h)/(1+s)
    E_mi = (e_s - h)/(1-s)
    shift = e_ap - e_ex
    print(f'States: ({c_ex[0][0]:.6g}, {c_ex[0][1]:.6g}), ({c_ex[1][0]:.6g}, {c_ex[1][1]:.6g})')
    E_df = pd.DataFrame({'Analytical':[E_pl, E_mi], 'Numerical E':e_ex,
                         'Approximated E':e_ap, 'Shift':shift})
    print(E_df)
    return e_ex


def Problem_1():
    #Calculating enegies and comparisons for part 1-4
    E = compare(0.18)
    #Sweeping through s for part 5
    s_range = np.linspace(0, 0.40, 401)
    E_1 = []
    E_2 = []
    for s in s_range:
        e, c = solve(s)
        E_1.append(e[0])
        E_2.append(e[1])
    
    plt.plot(s_range, E_1, label='Antisymmetric')
    plt.plot(s_range, E_2, label='Symmetric')
    plt.xlabel('s')
    plt.ylabel('E (eV)')
    plt.title('Energy vs. s')
    plt.plot([0.18, 0.18], E, 'ro', label='s = 0.18')  #Marking s = 0.18 energy
    plt.legend()
    plt.savefig("HW3P1.png", dpi=600)
    plt.show()
    plt.close()



# Problem 2 - Exact singlet of the Hubbard dimer

#Builds for t = 1
def build(U):
    H = np.array([[0, -2], [-2, U]])
    e, c = np.linalg.eigh(H)
    H_e = np.diag(e)
    return H_e, e, c


def Problem_2():
    Ut = (0,1,2,4,8,16)
    U_data = []
    for U in Ut:
        H_e, e, c = build(U)
        E_GS = e[0]    #Numerical ground state energy
        E_an = U/2 - np.sqrt(4+0.25*(U**2))    #analytic ground state energy
        P = np.abs(c[1,0])**2   #|c_I|^2
        J = -E_GS    #Single triplet gap
        if U>0:
            J_est = 4/U   #Large-U superexchange estimate
        else:
            J_est = None
        U_data.append({'U/t':U, 'E_GS/t':E_GS, 'E_an':E_an, 'P':P, 'J/t':J, 'J_est':J_est})
    U_df = pd.DataFrame(U_data)
    print(U_df)
    J_data = U_df['J/t'][1:]
    J_est_data = U_df['J_est'][1:]
    P_data = U_df['P'][1:]
    
    fig, (ax1,ax2) = plt.subplots(1,2, figsize=(10,4))
    
    ax1.plot(Ut[1:], J_data, label='Exact')
    ax1.plot(Ut[1:], J_est_data, label='Estimation')
    ax1.set_xlabel('U/t')
    ax1.set_ylabel('J')
    ax1.set_title('Single-Triplet Gap')
    ax1.legend()
    
    ax2.plot(Ut[1:], P_data)
    ax2.set_xlabel('U/t')
    ax2.set_ylabel('P')
    ax2.set_title('Ionic Probability')
    fig.savefig("HW3P2.png", dpi=600)
    plt.show()
    plt.close()
    
# Problem 3 - Slater–Koster matrix for an arbitrary bond    

hm = 7.62 # h^2/m_3 in eV A^2

#Harrison Coefficents (eV)
def calcV(d, p = False):
    Vss_sig = -1.32*hm/(d**2)
    Vsp_sig = 1.42*hm/(d**2)
    Vpp_sig = 2.22*hm/(d**2)
    Vpp_pi = -0.63*hm/(d**2)
    if p:  #limit text printing during recalls
        print(f'Vss_sig = {Vss_sig:.6g} eV\n',
              f'Vsp_sig = {Vsp_sig:.6g} eV\n',
              f'Vpp_sig = {Vpp_sig:.6g} eV\n',
              f'Vpp_pi = {Vpp_pi:.6g} eV\n')
    return Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi

#construct H_12 from sub-matricies
def Hbuild(R_hat, d):
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d)
    H_12 = np.zeros([4, 4])
    H_12[0,0] = Vss_sig
    H_12[0,1:] = Vsp_sig*R_hat.T
    H_12[1:, 0] = -Vsp_sig*R_hat
    H_12[1:, 1:] = -Vpp_pi*np.identity(3) + (Vpp_sig - Vpp_pi)*(np.outer(R_hat,R_hat.T))
    return H_12


def Problem_3():
    #Bond length and direction with verification
    R = np.array([3.2, 2.3, 2.6]) # in A
    d = np.linalg.norm(R)
    R_hat = R/d
    l, m, n = R_hat
    print(f'(l, m, n) =  ({l:.6g}, {m:.6g}, {n:.6g})\n',
          f'd = {d:.6g}\n',
          f'l^2 + m^2 + n^2 = {l**2 + m**2 + n**2}')
    
    #harrison coefficents
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d, True)
    H_pos = Hbuild(R_hat, d)
    H_pos_df = pd.DataFrame(H_pos, columns=['s', 'px', 'py', 'pz'], index=['s', 'px', 'py', 'pz'])
    print(H_pos_df)
    
    #verify Hermitian
    H_neg = Hbuild(-1*R_hat, d)
    test = np.sum(abs(H_pos - H_neg.T))
    print(test)
    
    
    #reverse bonds
    reversal = ((H_pos/H_neg) - 1)/-2
    print(reversal)    
    plot = seaborn.heatmap(H_pos_df, annot=True, fmt='.6g', annot_kws={'color':'black'}, cmap = 'coolwarm', center=0)
    plt.savefig("HW3P3.png", dpi=600)
    plt.show()
    plt.close()


# Problem 4 - O2 tight binding, cohesion, and magnetism


#build H matrix from submatricies using sub matricies
def Hmatrix(d, e_s = -34.02, e_p = -16.7):
    H_o = np.zeros([8, 8])
    Vss_sig, Vsp_sig, Vpp_sig, Vpp_pi = calcV(d)
    H_sub_e = np.diag([e_s, e_p, e_p, e_p])
    H_o[:4, :4] = H_sub_e
    H_o[4:, 4:] = H_sub_e
    
    H_sub =np.diag([Vss_sig, Vpp_sig, Vpp_pi, Vpp_pi])
    H_sub[3, 0] = -Vsp_sig
    H_sub[0, 3] = Vsp_sig
    H_o[:4, 4:] = H_sub
    H_o[4:, :4] = H_sub.T
    #check hermitian
    if np.max(abs(H_o - H_o.T)) != 0:
        print('Not Hermitian')
        return H_o
    else:
        e, c = np.linalg.eigh(H_o)
        return H_o, e, c

#Functions to define energies    
def Eband(d):
    occ = np.array([2,2,2,2,2,1,1,0])
    H_o, e, c = Hmatrix(d)
    E_band = np.sum(occ*e)
    return E_band

#centered finite difference to calibrate C
def calibrate(d, dl=1e-6):
    E_pl = Eband(d+dl)
    E_mn = Eband(d-dl)
    dE = (E_pl-E_mn)/(2*dl)
    C = 0.25*(d**5)*dE
    return C

def Etot(d, C):
    E_band = Eband(d)
    E_tot = E_band + C/(d**4)
    return E_tot

def Problem_4():
    e_s = -34.02
    e_p = -16.77
    d_0 = 1.208
    d_list = [1, 1.208, 1.5, 1.75, 2]
    E_list = []
    c_list = []
    #Construct H, diagonalize with E values
    for d in d_list:
        H_o, e, c = Hmatrix(d)
        E_list.append(e)
        c_list.append(c)
    #Classification of states
    labels = ['sigma(2s)', 'sigma*(2s)', 'sigma(2pz)',
              'pi(2px)', 'pi(2py)', 'pi*(2px)', 
              'pi*(2py)', 'sigma*(2pz)']
    basis = ['s1', 'px1', 'py1', 'pz1', 's2', 'px2', 'py2', 'pz2']
    E_df = pd.DataFrame(E_list, index=d_list, columns=labels)
    c_df = pd.DataFrame(c_list[1], index=basis, columns=labels)
    print('States for d = 1.208')
    print(c_df)
    print('Energy vs. d')
    print(E_df)
    
    #Occupied states for 12 electrons
    occ = np.array([2,2,2,2,2,1,1,0])
    occ_df = pd.DataFrame([occ], index=['Occupations'], columns=labels)
    print(occ_df)
    #bonding vs antibonding state indicies
    bonding = [0,2,3,4]
    antibonding = [1,5,6,7]
    #calculating bond order
    N_bond = np.sum(occ[bonding])
    N_anti = np.sum(occ[antibonding])
    bond_order = (N_bond - N_anti)/2
    print(f'N bonding orbitals = {N_bond}\n',
          f'N antibonding orbitals = {N_anti}\n',
          f'Bonding Order = {bond_order}')
    #Values for d  = 1.208
    E_sep = 2*(2*e_s + 4*e_p)
    E_band = Eband(d_0)
    C = calibrate(d_0)
    E_tot = Etot(d_0, C)
    del_E = E_tot - E_sep
    print(f'E_sep = {E_sep:.6g} eV\n',
          f'E_band = {E_band:.6g} eV\n',
          f'C = {C:.6g} eV*A^4\n',
          f'E_tot = {E_tot:.6g} eV\n',
          f'del_E = {del_E:.6g} eV\n',
          )
    #minimizing E_tot w.r.t d
    minimum = minimize_scalar(lambda d: Etot(d, C), bounds = (0.5, 2))
    d_eq = minimum.x
    E_coh = E_sep - minimum.fun
    print(f'd_eq = {d_eq:.6g}\n',
          f'E_coh = {E_coh:.6g}')
    
    ds = np.linspace(0.5, 2, 150)
    E_band_s = np.array([Eband(d)-E_sep for d in ds])
    V_rep = np.array([C/(d**4) for d in ds])
    del_E_s = np.array([Etot(d, C)-E_sep for d in ds])
    plt.plot(ds, E_band_s, label='E_band')
    plt.plot(ds, V_rep, label='V_rep')
    plt.plot(ds, del_E_s, label='delta E')
    plt.xlabel('d (Angstrom)')
    plt.ylabel('E (eV)')
    plt.legend()
    plt.savefig("HW3P4.png", dpi=600)   
    plt.show() 
    plt.close()
    
        
    
    


Problem_1()
Problem_2()
Problem_3()
Problem_4()