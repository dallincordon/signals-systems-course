#%%
import numpy as np
import sympy as sp

from numpy import linalg as LA
from IPython.display import Math, display
from sympy.physics.vector import vlatex
import fractions
import matplotlib.pyplot as plt
#%%
### Part A -------------------------------------------------------------#
def ip_l(f1,f2, lbound=-1, rbound=1):
    # inner_product_legendre
    vector = f1*f2
    dt = (rbound-lbound)/len(vector)
    integral = 0
    for i in range(len(vector)):
        integral += vector[i]*dt
    return integral

def normalize(vec):
    q = vec/np.sqrt(ip_l(vec,vec, -1, 1))
    return q

interval = np.linspace(-1,1,10000)
vec = []
for i in range(5):
    v = interval**i
    vec.append(v)
    
q1 = normalize(vec[0])

e2 = vec[1] - ip_l(vec[1],q1, -1, 1)*q1
q2 = normalize(e2)

e3 = vec[2] - ip_l(vec[2],q2, -1, 1)*q2 - ip_l(vec[2],q1, -1, 1)*q1
q3 = normalize(e3)

e4 = vec[3] - ip_l(vec[3],q3, -1, 1)*q3 - ip_l(vec[3],q2, -1, 1)*q2 - ip_l(vec[3],q1, -1, 1)*q1
q4 = normalize(e4)

e5 = vec[4] - ip_l(vec[4],q4, -1, 1)*q4  - ip_l(vec[4],q3, -1, 1)*q3 - ip_l(vec[4],q2, -1, 1)*q2 - ip_l(vec[4],q1, -1, 1)*q1
q5 = normalize(e5)

# New orthogonalized basis set
basis_l = np.array([q1, q2, q3, q4, q5])

plt.figure("Original Basis")
print("Original Basis")
for i in range(len(vec)):
    plt.plot(interval, vec[i])
#plt.show()

plt.figure("New Orthogonalized Basis (Legendre)")
print("New Orthogonalized Basis (Legendre)")
for i in range(len(basis_l)):
    plt.plot(interval, basis_l[i])
#plt.show()

#y0 = interval**0
#y1 = interval**1
#y2 = interval**2 - 1/3
#y3 = interval**3 - 3*interval/5
#y = np.array([y0, y1, y2, y3])

#plt.figure("Answer")
#for i in range(len(y)):
#    plt.plot(interval, y[i])
#plt.show()

#%% 
### Part B -------------------------------------------------------------#
f_l = np.exp(-vec[1])
basis_l = basis_l.T
f_approx_l = (basis_l @ LA.inv(basis_l.T @ basis_l) @ (basis_l.T)) @ f_l
error_f_l = f_l - f_approx_l
norm_error_f_l = np.sqrt(ip_l(error_f_l, error_f_l))
print("Norm of the error vector (Legendre):")
print(norm_error_f_l)

plt.figure("f_approx_l")
plt.plot(interval, f_l, 'o')
plt.plot(interval, f_approx_l)
#plt.show()

#%% 
### Part C -------------------------------------------------------------#
interval_c = np.linspace(-0.99979998,0.99979998,9998)
vec_c = []
for i in range(5):
    v_c = interval_c**i
    vec_c.append(v_c)

def ip_c(f1,f2, lbound = -0.99979998, rbound = 0.99979998):
    #inner_product_chebyshev
    vector = (1/np.sqrt(1-vec_c[2]))*f1*f2
    dt = (rbound-lbound)/len(f1)
    integral = 0
    for i in range(len(vector)):
        integral += vector[i]*dt
    return integral

def normalize_cheb(vec):
    q = vec/np.sqrt(ip_c(vec,vec, -1, 1))
    return q

q1_c = normalize_cheb(vec_c[0])

e2_c = vec_c[1] - ip_c(vec_c[1],q1_c, -1, 1)*q1_c
q2_c = normalize_cheb(e2_c)

e3_c = vec_c[2] - ip_c(vec_c[2],q2_c, -1, 1)*q2_c - ip_c(vec_c[2],q1_c, -1, 1)*q1_c
q3_c = normalize_cheb(e3_c)

e4_c = vec_c[3] - ip_c(vec_c[3],q3_c, -1, 1)*q3_c - ip_c(vec_c[3],q2_c, -1, 1)*q2_c - ip_c(vec_c[3],q1_c, -1, 1)*q1_c
q4_c = normalize_cheb(e4_c)

e5_c = vec_c[4] - ip_c(vec_c[4],q4_c, -1, 1)*q4_c - ip_c(vec_c[4],q3_c, -1, 1)*q3_c - ip_c(vec_c[4],q2_c, -1, 1)*q2_c - ip_c(vec_c[4],q1_c, -1, 1)*q1_c
q5_c = normalize_cheb(e5_c)

# New orthogonalized basis set (Chebyshev)
basis_c = np.array([q1_c, q2_c, q3_c, q4_c, q5_c])

plt.figure("New Orthogonalized Basis (Chebyshev)")
print("New Orthogonalized Basis (Chebyshev)")
for i in range(len(basis_c)):
    plt.plot(interval_c, basis_c[i])
#plt.show()
# %%
### Part D -------------------------------------------------------------#
f_c = np.exp(-vec_c[1])
basis_c = basis_c.T
f_approx_c = (basis_c @ LA.inv(basis_c.T @ basis_c) @ (basis_c.T)) @ f_c
error_f_c = f_c - f_approx_c
norm_error_f_c = np.sqrt(ip_c(error_f_c, error_f_c))
print("Norm of the error vector (Chebyshev):")
print(norm_error_f_c)

plt.figure("f_approx_c")
plt.plot(interval_c, f_c, 'o')
plt.plot(interval_c, f_approx_c)
plt.show()

#%%
### Part E -------------------------------------------------------------#
print("Norm of the error vector (Legendre):")
print(norm_error_f_l)
print("Norm of the error vector (Chebyshev):")
print(norm_error_f_c)