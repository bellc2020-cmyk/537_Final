#Chapter 2 Homework
#PHYS 537
#Christopher Bell

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.constants import hbar, m_e, electron_volt
from itertools import product
from collections import Counter
import pandas as pd




# Problem 1 - Variational ground state in a one-dimensional box


def Problem_1():    
    
    #Setting up Gauss–Legendre quadrature for 0 to 1
    f, w = np.polynomial.legendre.leggauss(200)
    f = 0.5*(f+1)
    w = 0.5*w
    
    #Solving for energy values and coeffiecents for M = 5
    Energy, Coeff = solve(f, w)
    
    #Plotting Ground State
    wf_plot(Coeff)
    
    #Printing lowest E_M and the variational upper bound
    print('Energies:', Energy)   
    E_M = min(Energy)
    print(f'E_M:{E_M:.6f}, E_M bound: {(E_M-0.5*np.pi**2)}')

# Functions for basis function used in S and derivative of the basis used in H
def basis (x,j):
    return (1-x)*x**(j+1)

def basis_deriv (x,j):
    return ((-j-2)*x+j+1)*x**j

# Building H and S for the functions and weights from the Gauss–Legendre quadrature
def build(M, f, w):
    size = M+1
    #Create empty matricies
    s = np.zeros((size,size))
    h = np.zeros((size,size))
    for i in range(size):
        for j in range(size):
            #Calculate each value for the matrix from the given equations
            s[i,j]=np.sum(w*basis(f, i)*basis(f, j))
            h[i,j]=np.sum(w*basis_deriv(f, i)*basis_deriv(f, j))*0.5
    return s,h

#Solve Hc=ESc
def solve(f, w):
    energy = []
    for M in range(6):
        s, h = build(M, f, w)
        e, c = sp.linalg.eigh(h, s)
        #Record energy for each M
        energy.append(e[0])
    #Return all energies and vectors to calculate M=5 wavefuction
    return energy, c[:,0]

#Build plot of numerical wavefuction and exact wavefunction
def wf_plot(c):
    x = np.linspace(0, 1, 1001)
    psi = np.zeros_like(x)
    psi_ex = np.sqrt(2)*np.sin(np.pi*x)
    
    #Builds numerical wf for M=5 from basis function and M=5 c for each available j
    for j, cj in enumerate(c):
        psi += cj * basis(x,j)
        
    #Normalize wf
    norm=np.sqrt(np.trapz(psi**2, x))
    psi/=norm
    
    #Calculate Max diff between numerical and exact
    max_diff=np.max(np.abs(psi - psi_ex))
    
    #Create plot
    plt.plot(x, psi, label="M = 5")
    plt.plot(x, psi_ex, label="Exact")
    plt.xlabel('x')
    plt.ylabel("psi(x)")
    plt.title('Exact and Estimated Ground State')
    plt.legend()
    plt.text(0.2, 0.2, f'Max Difference = {max_diff:.6f}')
    plt.show()
    
        
    
# Problem 2 - Periodic state counting and Fermi filling


def Problem_2():
    #Sets constants
    N = 54
    L = 1e-9
    q_allow, degen = enum() #returns allowed q values and degeneracies
    df_allow = pd.DataFrame({'q':q_allow, 'g(q)':[degen[q] for q in q_allow], '2g(q)':[2*degen[q] for q in q_allow]})
    print(df_allow)
    q_f, shells = fill(N, q_allow, degen) #fills shells, returns info on shells
    df_fill = pd.DataFrame(shells, columns=['q', 'g(q)', 'capacity', 'occupied']) #makes table for shells
    print(df_fill)
    
    E_fin, k_fin, E_0 = finite(N, L, q_f) #Calculates finite-cell fermi wavevector, energy in eV
    E_con, k_con = continuum(N,L) #calculates continuum estimates
    pct_diff = 100*(E_con-E_fin)/E_fin #calc percent diffs
    print(f'Finite-cell Wavenumber: {k_fin:.6f}', 
          f'\nFinite-cell Fermi Energy: {E_fin:.6f}',
          f'\nPercent Difference: {pct_diff:.6f}%')
    shell_plots(q_allow, degen, E_fin, k_fin, E_0, E_con, k_con, N, L, q_f) #plot stem and historgram
    

#Calculates possible q and associated degeneracies
def enum():
    #Calc possible q
    trips = list(product(range(-8, 9), repeat=3)) 
    q = []
    for nx, ny, nz in trips:
        q.append(nx**2+ny**2+nz**2)
    
    degen = Counter(q) #Count degeneracies
    q_allow = sorted(degen)[:12]  #sort allowed q by degeneracies 
    return q_allow, degen
 
#Fills shells with electrons   
def fill(N, q_allow, degen):
    N_1 = N
    q_f = None
    shells = []
    for q in q_allow:
        g = degen[q] #degeneracy of q
        cap = 2*g #capacity 2x degen
        oc = min(N_1, cap) #check if shell can fill completely 
        N_1 = N_1-oc #remove from remaining e
        shells.append([q, g, cap, oc]) #record q, g, shell capacity, e in shell
        if oc>0: #record last occupied shell
            q_f = q
        if N_1 == 0: #end if no more e
            break
        
    return q_f, shells

#Calculates finite-cell fermi wavevector, energy in eV
def finite(N, L, q_f):
    E_F = (hbar**2 * (2*np.pi/L)**2 )/(2*m_e) 
    E_F /= electron_volt
    E_F_finite = E_F*q_f
    k_F_finite = 2*np.pi*np.sqrt(q_f) / L
    
    return E_F_finite, k_F_finite, E_F

#calculates continuum estimates
def continuum(N, L):
    n = N/(L**3)
    k_F = (3*np.pi**2*n)**(1/3)
    E_F = (hbar**2*k_F**2)/(2*m_e)
    E_F/=electron_volt
    return E_F, k_F


#plot stem and historgram
def shell_plots(q_allow, degen, E_fin, k_fin, E_0, E_con, k_con, N, L, q_f):
    g_vals = []
    cap_vals = []
    for q in q_allow:  #Pull values from q array
        d=degen[q]
        g_vals.append(d)
        cap_vals.append(d)
    q_states = np.repeat(q_allow, cap_vals)
    
    q_c = E_con/E_0 #Calculate contiuum E in terms of q
    
    #Build stem plot
    plt.stem(q_allow, cap_vals)
    plt.axvline(q_f, label=(f'Finite-Cell E_F = {E_fin:.6f}, eV'), color = 'red')
    plt.axvline(q_c, label=(f'Continuum E_F = {E_con:.6f}, eV'), color = 'blue')
    plt.xlabel('q')
    plt.ylabel('Shell capacity')
    plt.legend()
    plt.show()
    
    #Build histogram
    bins = np.arange(-.5, q_allow[-1], 1 )
    plt.hist(q_states, bins)
    plt.axvline(q_f, label=(f'Finite-Cell E_F = {E_fin:.6f}, eV'), color = 'red')
    plt.axvline(q_c, label=(f'Continuum E_F = {E_con:.6f}, eV'), color = 'blue')
    plt.xlabel('Energy (E/E_0)')
    plt.ylabel('Number of states')
    plt.legend()
    plt.show()
        

# Problem 3 - Hartree–Fock exchange in jellium

HF_eV=27.2113862 #Hartree to eV conversion

#F(x) implementation
def F(x):
    
    #If statements check limiting cases
    if x == 1:
        return 1
    elif x == 0:
        return 2
    else:
        return 1+(1-x**2)/(2*x)*np.log(abs((1+x)/(1-x)))


#Energy calculations in terms of r, k
def k_F(r):
    return (9*np.pi/4)**(1/3)/r

def Sigma(k, r):
    kf = k_F(r)
    x = k/kf
    return -kf*F(x)/np.pi

def eps_HF(k, r):
    return k**2/2 + Sigma(k, r)

def eps_free(k):
    return k**2/2

def EN(r):
    kf = k_F(r)
    return 3*kf**2/10-3*kf/(4*np.pi)


#Orbital dispersion plot for given r 
def disp_plot(r):
    kf = k_F(r)
    x_vals = np.linspace(0,1.5,1001)
    k_vals = x_vals*kf
    E_free = np.array([HF_eV*eps_free(k) for k in k_vals]) #Calculating free, HF energy in eV
    E_HF = np.array([HF_eV*eps_HF(k, r) for k in k_vals])
    plt.plot(x_vals, E_free, color='blue', label='Free electron')
    plt.plot(x_vals, E_HF, color='red', label='Hartree–Fock')
    plt.axvspan(0, 1, alpha = 0.25, color='yellow', label='Occupied interval')  #Occupied for 0<k<k_f, x = k/k_f, occupied for 0<x<1
    plt.axvline(1, color='black', label='k=k_f')
    plt.title(f'r={r}')
    plt.xlabel('x')
    plt.ylabel('E (eV)') 
    plt.legend()
    plt.show()
    
#Estimating slope at x=1
def slope_est(r):
    kf = k_F(r)
    slopes = []
    for d in range(1, 7):
        #Calcualte symmetric difference for given delta
        x_plus = 1+10**(-1*d)
        x_min = 1-10**(-1*d)
        k_plus = x_plus*kf 
        k_min = x_min*kf
        eps_plus = eps_HF(k_plus, r)
        eps_min = eps_HF(k_min, r)
        slope = (eps_plus-eps_min)/(x_plus-x_min)
        slopes.append(slope)
    
    df_slope = pd.DataFrame({'log(delta)':[-1*d for d in range(1,7)], 'slope':[f'{s:.6f}' for s in slopes]}) #slope table
    print(df_slope)

    
def Problem_3():
    
    for r in 1,2:
        #Plot dispersions
        disp_plot(r)
        #calculate and report energies in eV
        kf = k_F(r)
        e_free = HF_eV * eps_free(kf)
        e_HF = HF_eV * eps_HF(kf, r)
        KE = HF_eV * 0.3 * kf**2
        E_ex = HF_eV * (-3/(4*np.pi))*kf
        E_HFN = HF_eV * EN(r)
        print(f'r = {r}, k_f = {kf:.6f}, e_free = {e_free:.6f}, e_HF = {e_HF:.6f}, '
              f'Ave KE = {KE:.6f}, ex E = {E_ex:.6f}, E_HF/N = {E_HFN:.6f}')
    
    slope_est(r) #slope estimation
        
print('--- Problem 1 ---')    
Problem_1()
print('\n--- Problem 2 ---\n')
Problem_2()  
print('\n--- Problem 3 ---\n')
Problem_3()


