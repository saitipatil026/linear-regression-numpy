import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 1.5, 2.0, 2.5, 4])
y_array = np.array([100000, 150000, 200000, 300000, 700000])

def compute_model_output(x, w, b, m):
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
        
    return f_wb

f_wb =compute_model_output(x_train, 200000, -100000, x_train.shape[0])

plt.scatter(x=x_train, y=y_array, marker="x", c="r")

plt.title("Housing Prices")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')

plt.plot(x_train, f_wb, c='b',label='Our Prediction')
plt.legend()
plt.show()


