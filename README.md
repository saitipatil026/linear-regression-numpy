# Linear Regression with NumPy

A beginner machine learning project exploring the fundamentals of **Linear Regression** using Python, NumPy, and Matplotlib.

## About the Project

This project is part of my journey into Machine Learning. I am learning how a linear regression model makes predictions using training data and how parameters such as weight and bias affect the prediction.

## Technologies Used

- Python
- NumPy
- Matplotlib

## What I Learned

- Creating NumPy arrays
- Understanding training data (`x_train` and `y_train`)
- Calculating the number of training examples
- Implementing a linear regression model
- Understanding weight (`w`) and bias (`b`)
- Computing model predictions using:

  \[
  f_{w,b}(x) = wx + b
  \]

- Visualizing training data and predictions using Matplotlib

## Example

The model predicts house prices based on house size.

```python
def compute_model_output(x, w, b, m):
    f_wb = np.zeros(m)

    for i in range(m):
        f_wb[i] = w * x[i] + b

    return f_wb
```

## Project Structure

```text
linear-regression-numpy/
├── main.py
├── README.md
└── .gitignore
```

## Future Improvements

- Implement a cost function
- Learn and implement gradient descent
- Find optimal weight and bias
- Improve model predictions

## Learning Resources

- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Machine Learning Specialization – DeepLearning.AI](https://www.coursera.org/specializations/machine-learning-introduction)

---

This project is a work in progress as I continue learning Machine Learning.
