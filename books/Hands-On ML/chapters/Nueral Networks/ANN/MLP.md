# MLP
By stacking multiple [[Perceptron|perceptrons]], we obtain a **multilayer perceptron**, or #MLP: an ANN composed of **an input layer, one or more hidden layers, and an output layer** of artificial neurons. This added depth allows it to learn **nonlinear** patterns that a single perceptron cannot, such as the XOR problem.

![[9-6.png]]
> The XOR classification problem and an MLP that solves it.

## Architecture
The layers between the input and the output are called **hidden layers** (originally made of TLUs). The layers close to the input are usually called the **lower layers**, and the ones close to the outputs the **upper layers**.

![[9-7.png]]
> Architecture of a MLP with two inputs, one hidden layer of four neurons, and three output neurons.

The signal flows in only one direction (from inputs to outputs), so this architecture is a **feedforward neural network**, or #FNN.

When an ANN contains a deep stack of hidden layers, it is a **deep neural network**, or #DNN. The field of #deep-learning studies DNNs, and more generally models containing deep stacks of computations.

> [!note] How deep is "deep"?
> In the 1990s, an ANN with more than two hidden layers was considered deep. Nowadays it's common to see dozens or even hundreds of layers, so the definition is quite fuzzy.

## Backpropagation
#backpropagation is the standard **training procedure** for neural networks. It combines:
- **Reverse-mode automatic differentiation** (reverse-mode autodiff) to compute the gradient of the loss with respect to every weight and bias.
- **Gradient descent** (or one of its variants) to update those parameters using the computed gradients.

The algorithm processes one **mini-batch** at a time. For each mini-batch, it performs a **forward pass** followed by a **backward pass**, then updates the parameters. Repeating this over the entire training set constitutes one **epoch**, and training typically requires many epochs.

For each mini-batch:

- Compute the output of every layer. Starting with the input matrix $\mathbf{X}$, each layer computes its activations using $\mathbf{Y} = \varphi(\mathbf{X}\mathbf{W} + \mathbf{b})$, passing the result to the next layer until the network produces its predictions. The **intermediate activations** are stored, since they are needed during the backward pass. 
- Compute the **loss**, which measures the difference between the predictions and the target values.
- Compute the gradient of the loss with respect to each output-layer parameter using the **chain rule**.
- **Propagate** these gradients backward through the hidden layers, again applying the chain rule to compute the gradient of the loss with respect to every weight and bias in the network. 
- **Update** all weights and biases using a #gradient-descent step (or another optimizer such as Adam).

> [!warning] Initialize weights randomly
> Hidden-layer weights must be initialized **randomly**. Otherwise, neurons in the same layer remain identical throughout training, causing the layer to behave as if it contained only a single neuron. Random initialization **breaks this symmetry**.
> 

## Activation Functions
For backpropagation to work, neurons must use a **differentiable activation function**. Early perceptrons used the **step function**, whose derivative is zero almost everywhere, making gradient-based optimization impossible. The **logistic (sigmoid) function**

$$
\sigma(z)=\frac{1}{1+\exp(-z)}
$$

solved this problem because it is continuous and differentiable, allowing backpropagation to compute meaningful gradients.

Today, many activation functions are used. The most common are:

- **Sigmoid**: $\sigma(z)=1/(1+\exp(-z))$. Its outputs lie between 0 and 1, making it useful for probabilities. However, it saturates for very large positive or negative inputs, causing gradients to become very small (vanishing gradients).
- **Hyperbolic tangent**: $\tanh(z)=2\sigma(2z)-1$. Like the sigmoid, it is smooth and differentiable, but its outputs range from –1 to 1. Because its outputs are centered around zero, optimization often converges faster than with the sigmoid.
- **Rectified Linear Unit (ReLU)**: $\text{ReLU}(z)=\max(0,z)$. Although it is not differentiable at $z=0$, this is rarely an issue in practice. Because it is simple to compute and does not saturate for positive inputs, it helps mitigate the vanishing gradient problem and has become the default activation function for most neural networks.

![[9-8.png]]
> Activation functions (left) and their derivatives (right).

> [!note] Why do we need them?
> Without activation functions, every layer performs only a **linear transformation**. Since the composition of linear functions is itself linear, stacking multiple linear layers is equivalent to using a single linear layer. For example, $$f(x)=2x+3,\qquad g(x)=5x-1$$ gives $$f(g(x))=10x+1$$ which is still linear.
> 
> Nonlinear activation functions give neural networks the ability to learn complex, nonlinear relationships. In fact, a neural network with nonlinear activations and enough hidden units can approximate any continuous function.

