# Perceptron
The #perceptron is the **simplest ANN architecture**, invented in 1957 by *Frank Rosenblatt*. It's a single layer of artificial neurons, each computing a weighted sum of the inputs and applying a step function to it.

## Threshold Logic Unit
The perceptron is built on a simple type of artificial neuron called **threshold logic unit** (TLU).

The TLU first computes a linear function of its inputs:
$$
z = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b = \mathbf{w}^{\!\top}\mathbf{x} + b
$$
then applies a **step function** to the result: $h_{\mathbf{w}}(\mathbf{x}) = \text{step}(z)$.

![[9-4.png]]
> The **model parameters** are the input weights $\mathbf{w}$ and the bias term $b$.

The most common step function is the **Heaviside** function; sometimes the **sign** function is used instead (both assume a threshold of 0):
$$
\text{heaviside}(z) =
\begin{cases}
0 & \text{if } z < 0 \\
1 & \text{if } z \ge 0
\end{cases}
\qquad
\text{sgn}(z) =
\begin{cases}
-1 & \text{if } z < 0 \\
0 & \text{if } z = 0 \\
+1 & \text{if } z > 0
\end{cases}
$$

A single TLU can already do **linear binary classification**: it computes a linear function of the inputs, and outputs the positive class if the result exceeds the threshold, the negative class otherwise. You could, for example, use one TLU to classify [[Iris|iris flowers]] based on petal length and width — training it means finding the right $w_1$, $w_2$ and $b$.

## Architecture
A perceptron is composed of **one or more TLUs organized in a single layer**, where every TLU is connected to every input. Such a layer is called a fully connected layer, or dense layer. The inputs constitute the **input layer**, and since the layer of TLUs produces the final outputs, it's the **output layer**.

![[9-5.png]]
> Architecture of a perceptron with two inputs and three output neurons. This perceptron classifies instances simultaneously into three different binary classes, which makes it a multilabel classifier.

Thanks to linear algebra, the outputs of a whole layer can be computed for **several instances at once**:
$$
\mathbf{Y} = \varphi(\mathbf{X}\mathbf{W} + \mathbf{b})
$$
- $\mathbf{Y}$ is the **output matrix**: one row per instance, one column per neuron.
- $\mathbf{X}$ is the **input matrix**: one row per instance, one column per input feature.
- $\mathbf{W}$ is the **weight matrix** with all the connection weights: one row per input feature, one column per neuron.
- $\mathbf{b}$ is the **bias vector**: one bias term per neuron.
- $\varphi$ is the **activation function**.

## Training: the Perceptron Learning Rule
The perceptron is fed one training instance at a time and makes its predictions; for every output neuron that got it wrong, it reinforces the connection weights from the inputs that would have contributed to the correct prediction:
$$
w_{i,j}^{\text{(next step)}} = w_{i,j} + \eta\left(y_j - \hat{y}_j\right)x_i
$$
- $w_{i,j}$ is the connection weight between the $i$-th input and the $j$-th neuron.
- $x_i$ is the $i$-th input value of the current training instance.
- $\hat{y}_j$ is the output of the $j$-th output neuron for the current instance.
- $y_j$ is the target output of the $j$-th output neuron for the current instance.
- $\eta$ is the #learning-rate.

The decision boundary of each output neuron is **linear**, so perceptrons can't learn complex patterns (just like logistic regression classifiers). However, if the training instances are **linearly separable**, Rosenblatt proved this algorithm converges to a solution — the **perceptron convergence theorem**. That solution isn't unique: when data is linearly separable there's an infinity of separating hyperplanes.

## In Scikit-Learn
#sklearn provides a `Perceptron` class that works pretty much as you'd expect:

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = (iris.target == 0)  # Iris setosa

per_clf = Perceptron(random_state=42)
per_clf.fit(X, y)

X_new = [[2, 0.5], [3, 1]]
y_pred = per_clf.predict(X_new)  # array([ True, False])
```

> [!warning] Prefer logistic regression
> Contrary to logistic regression classifiers, perceptrons **do not output a class probability**. They also use **no regularization** by default, and training stops as soon as there are no more prediction errors on the training set, so the model typically **generalizes worse** than logistic regression or a linear SVM classifier. They may train a bit faster, though.

