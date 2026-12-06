import numpy as np
import matplotlib.pyplot as plt
import math

x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
y_train = np.array([250, 300, 480,  430,   630, 730,])

def computer_cost(x, y, w, b):
    m = x.shape[0]
    cost_sum = 0
    for i in range(m):
        f_wb = (w * x[i]) + b
        cost = (f_wb - y[i]) ** 2
        cost_sum = cost_sum + cost
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost

def compute_gradient(x, y, w, b): 
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0

    for i in range(m):
        f_wb = (w * x[i]) + b
        dj_dw_i = (f_wb - y[i]) * x[i]
        dj_db_i = (f_wb - y[i])
        dj_dw += dj_dw_i
        dj_db += dj_db_i
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw, dj_db

def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function): 
    J_history = []
    p_history = []
    b = b_in
    w = w_in
    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w , b) 
        b = b - alpha * dj_db
        w = w - alpha * dj_dw
        if i<100000:     
            J_history.append( cost_function(x, y, w , b))
            p_history.append([w,b])
 
    return w, b, J_history, p_history

w_init = 0
b_init = 0

iterations = 10000
tmp_alpha = 1.0e-2

W, P, J_hist, P_hist = gradient_descent(x_train, y_train, w_init, b_init, tmp_alpha, iterations, computer_cost, compute_gradient)
print(f"Final w: {W}")
print(f"Final b: {P}")
print(f"Final cost: {J_hist[-1]}")