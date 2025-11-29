#!/usr/bin/env python

__authors__ = "Pierre Beauvain, Zakaria Berrahal"
__emails__ = "pierre.beauvain[at]etu.uca.fr, zakaria.berrahal[at]etu.uca.fr"

import matplotlib.pyplot as plt
import numpy as np
import sys
import getopt
import utility_functions.lasso as lasso
import scipy.sparse as sp
import cProfile, pstats


SAVE_FIG = True
DISPLAY_RESIDUALS = True
SEED = 42

# use the same random generator for every functions
RANDOM_GENERATOR = np.random.default_rng(seed=SEED)

# option definition
args = sys.argv[1:]
options = "hd:A:b:r:sl:p"
long_options = [
    "Help",
    "dataset=",
    "regularisation=",
    "lambda=",
    "sparse",
    "evolution_it=",
    "evolution_res=",
    "profile"
    ]

# flag whether the help is displayed
FLAG_help = False
FLAG_dataset = False
FLAG_lambda = False
FLAG_regularisation = False
FLAG_A = False
FLAG_b = False
FLAG_sparse = False
FLAG_evolution_it = False
FLAG_evolution_res = False
FLAG_profile = False


arguments, values = getopt.getopt(args, options, long_options)
try:
    arguments, values = getopt.getopt(args, options, long_options)
    for currentArg, currentVal in arguments:
        if (currentArg in ("-h", "--Help")):
            FLAG_help = True
            
            with open("man_lasso", "r") as f:
                print(f.read())
        else:

            # if there is any conflict between
            # d, A, b: we use the default value below 
            if FLAG_dataset or (currentArg in ("-d", "--dataset")):
                FLAG_dataset = True

                choice = 3
                data = np.loadtxt(currentVal)
                A = data[:, :-1]
                b = data[:,-1]
            
            elif (currentArg in ("-A")) and not FLAG_dataset:
                FLAG_A = True
                
                choice = 2
                A = np.loadtxt(currentVal)
            
            elif currentArg in ("-b") and not FLAG_dataset:
                FLAG_b = True

                choice = 2
                b = np.loadtxt(currentVal)
            
            elif (currentArg in ("-r", "--regularisation")) and FLAG_evolution_it == False:
                FLAG_regularisation = True
                r = float(currentVal)
            
            
            elif currentArg in ("-l", "--lambda"):
                FLAG_lambda = True
                
                lam = float(currentVal)
            

            elif currentArg in ("-s", "--sparse"):
                FLAG_sparse = True
            

            elif (currentArg == "--evolution_it") and FLAG_regularisation == False:
                FLAG_evolution_it = True
                output_it = currentVal

            elif currentArg =="--evolution_res":
                FLAG_evolution_res = True
                output_res = currentVal

            elif currentArg in ("-p", "--profile"):
                FLAG_profile = True

except getopt.error as err:
    print(str(err))

# set default values
if not FLAG_lambda:
    lam = 1

if not FLAG_regularisation:
    r = 1000

if not FLAG_evolution_res:
    output_res = "residus.png"

if not FLAG_evolution_res:
    output_res = "iterations.png"

if not (FLAG_dataset or FLAG_A or FLAG_b):
    choice = 1
    m = 50
    n = 100
    p = (100/m)/n

    x0 = sp.random_array((n, 1), density=p, rng=RANDOM_GENERATOR)

    A = RANDOM_GENERATOR.standard_normal(size=(m, n))
    A = A@sp.diags(diagonals=(1/(np.sqrt(np.sum(A**2, axis=0)).T)), offsets=0, shape=(n, n))

    b = A@x0 + np.sqrt(0.001)\
        *RANDOM_GENERATOR.standard_normal(size=(m, 1))

    lam_max = np.linalg.norm(A.T@b, np.inf)
    lam = 0.1*lam_max


# if help hasn't been displayed
if not FLAG_help:
    if FLAG_profile:
        pr = cProfile.Profile()
        pr.enable()
        x_exp, zk, uk, residus, k, flag = lasso.lav(A, b, r=r, eps1=1e-4, lam=lam, sparse=FLAG_sparse)
        pr.disable()
        pr.dump_stats(f"./prof/profiler_output-r{r}{'-s' if FLAG_sparse else ''}.prof")

        stream = open(f'./prof/profiler_output-r{r}{"-s" if FLAG_sparse else ""}.txt', 'w')
        stats = pstats.Stats(f"./prof/profiler_output-r{r}{'-s' if FLAG_sparse else ''}.prof", stream=stream)
        stats.sort_stats('cumtime')
        stats.print_stats()

    elif FLAG_evolution_it:
        r_list = []
        k_list = []
        flag_list = []
        """
        for r in np.array([i*10**j for i in range(1, 5) for j in range(6)]).flatten():
            x_exp, zk, uk, residus, k, flag = lasso.lav(A, b, r=r, eps1=1e-4, lam=lam)
            it_dict[r] = k
        """
        for r in range(1, 10):
            x_exp, zk, uk, residus, k, flag = lasso.lav(A, b, r=r, eps1=1e-4, lam=lam, sparse=FLAG_sparse)
            r_list.append(r)
            k_list.append(k)
            flag_list.append(flag)
        r_list = np.array(r_list)
        k_list = np.array(k_list)
        flag_list = np.array(flag_list)

        plt.figure(figsize=(5, 5))
        plt.xlabel("r")
        plt.ylabel("n itérations")
        #plt.xscale('log')
        #plt.yscale('log')
        plt.scatter(r_list[flag_list==3], k_list[flag_list==3], marker="+", color="b", label="convergence")
        plt.scatter(r_list[flag_list!=3], k_list[flag_list!=3], marker="+", color="r", label="divergence")

        plt.legend()

        plt.title("Evolution du nombre d'itérations\n en fonction de r")
        plt.show()
        if SAVE_FIG:
            plt.savefig(output_it)

    else:
        x_exp, zk, uk, residus, k, flag = lasso.lav(A, b, r=r, eps1=1e-4, lam=lam, sparse=FLAG_sparse)

    

    if FLAG_evolution_res:
        plt.figure(figsize=(5, 5))
        plt.xlabel("k")
        plt.ylabel("résidus")
        plt.scatter(range(1, k+1), residus, marker="+")
        plt.title("Evolution du résidu au cours\ndes itérations")
        plt.show()
        if SAVE_FIG:
            plt.savefig(output_res)

    else:
        print("", file=sys.stderr)
        print(f"Iteration {k}", file=sys.stderr)
        print( "=============", file=sys.stderr)
        print(f"flag = {flag}", file=sys.stderr)
        print(f"""1/2 * ||Ax-b||^2_2 + \lambda ||x||1 = {residus[-1]}""", file=sys.stderr)

