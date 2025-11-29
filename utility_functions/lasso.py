#!/usr/bin/env python

__authors__ = "Pierre Beauvain, Zakaria Berrahal"
__emails__ = "pierre.beauvain[at]etu.uca.fr, zakaria.berrahal[at]etu.uca.fr"

import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import sys
from typing import Optional

ITER_MAX = 10**5

def sto(x:np.ndarray, kappa:float)->np.ndarray:
    return np.sign(x)*np.maximum(0, np.abs(x)-kappa)
    

def lav(
        A:np.ndarray, 
        b:np.ndarray,
        r:float,
        eps1:float=1e-6,
        eps2:float=1e-5,
        iter_max=ITER_MAX,
        x0:Optional[np.ndarray]=None,
        z0:Optional[np.ndarray]=None,
        u0:Optional[np.ndarray]=None,
        sparse:bool=False,
        lam:float=1,
        )->tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list,
            bool,
            int
            ]:

    assert r>0
    n = A.shape[1]
    if sparse:
        spA = sp.csr_array(A)
        spA_T = np.transpose(spA)
        spM = spA_T@spA
        spAr = spM + r*sp.eye(m=n, n=n)
        c, low = la.cho_factor(spAr.toarray())
        N = spA_T@b
    else:
        A_T = np.transpose(A)
        M = A_T@A
        Ar = M + r*np.eye(n)
        c, low = la.cho_factor(Ar)
        N = A_T@b

    xk = x0 if x0 is not None else np.zeros(n)
    zk = z0 if z0 is not None else np.zeros(n)
    uk = u0 if u0 is not None else np.zeros(n)
    flag = 0
    k = 0
    residus = []

    while not flag:
        
        k+=1
        xkp1 = la.cho_solve((c, low), N+r*(zk-uk))
        zkp1 = sto(xkp1+uk, lam/r)
        ukp1 = uk + (xkp1 - zkp1)

        if k == iter_max:
            
            print("lav_error: iter_max reached", file=sys.stderr)
            flag = 1
        
        elif (np.linalg.norm(xk-xkp1)+np.linalg.norm(zk-zkp1)+np.linalg.norm(uk-ukp1))/\
            (np.linalg.norm(xkp1)+np.linalg.norm(zkp1)+np.linalg.norm(ukp1))< eps1:
            

            norm = np.linalg.norm(xkp1-zkp1, np.inf) 
            
            if norm >=eps2:
                
                print("lav_error: divergence ||xkp1 - zkp1||inf >=eps2", file=sys.stderr)
                print(f"||xkp1 - zkp1||inf = {norm}", file=sys.stderr)
                flag = 2
            
            else:

                print(f"||xkp1 - zkp1||inf = {norm}", file=sys.stderr)
                print(f"k = {k}", file=sys.stderr)
                flag = 3
        
        xk = xkp1
        zk = zkp1
        uk = ukp1
        if sparse:
            residus.append((np.linalg.norm(spA@xk-b, 2)**2)/2+lam*np.linalg.norm(xk, 1))
        else:
            residus.append((np.linalg.norm(A@xk-b, 2)**2)/2+lam*np.linalg.norm(xk, 1))

    return xk, zk, uk, residus, k, flag
