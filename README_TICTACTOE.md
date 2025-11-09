# Tic-Tac-Toe with Neural Network (MLP)

## Description

This project implements a Tic-Tac-Toe game with AI using **Multilayer Perceptron (MLP)** - a basic type of neural network.

## MLP Architecture (According to Paper Specification)

```
Input Layer:    18 neurons (9 X positions + 9 O positions + bias)
                     ↓
Hidden Layer 1: 64 neurons (activation: Sigmoid)
                     ↓
Hidden Layer 2: 64 neurons (activation: Sigmoid)
                     ↓
Output Layer:   9 neurons  (move probabilities)
```

## How it works

1. **Input**: Board state (18 features: 9 for X positions + 9 for O positions)
2. **Processing**: MLP processes through 2 hidden layers with Sigmoid activation
3. **Output**: 9 probability values for 9 positions (0.0 - 1.0)
4. **Decision**: Choose valid position with highest probability

## Training

- **Method**: Supervised Learning
- **Data**: Random games (keep only games where X wins or draws)
- **Loss function**: Mean Squared Error (MSE)
- **Optimizer**: Gradient Descent with backpropagation

## How to run

### 1. Training and playing

```bash
python tictactoe_mlp.py
```

The program will:
1. Create and train MLP
2. Start game with AI

## How to play

```
Position layout:
  0 | 1 | 2
  ---------
  3 | 4 | 5
  ---------
  6 | 7 | 8

Enter numbers 0-8 to make your move
You are X (go first)
AI is O
```

## Customize Training

In `tictactoe_mlp.py`, you can change:

```python
# Number of games to generate training data
network = train_mlp(network, num_games=1500, ...)

# Number of training epochs
network = train_mlp(network, epochs=80, ...)

# Learning rate (smaller for Sigmoid)
network = train_mlp(network, learning_rate=0.005, ...)
```

## Customize MLP Architecture

Modify in the `create_mlp()` function:

```python
def create_mlp():
    network = [
        Dense(18, 128),    # Increase hidden layer neurons
        Sigmoid(),
        Dense(128, 128),   # Add more layers
        Sigmoid(),
        Dense(128, 9),
        Sigmoid()
    ]
    return network
```

## Files in project

- `tictactoe_mlp.py` - Main file with simple MLP
- `network.py` - Training and prediction functions
- `dense.py` - Dense layer implementation
- `layer.py` - Base layer class
- `activations.py` - Activation functions (Tanh, Sigmoid)
- `losses.py` - Loss functions (MSE)

## Requirements

```bash
numpy
```

## Tips for better AI performance

1. **Increase training data**: `num_games=5000`
2. **Train longer**: `epochs=200`
3. **Adjust learning rate**: try `0.001` or `0.1`
4. **Increase neurons**: `Dense(18, 128)` instead of 64
5. **Add hidden layers**: add 1-2 more Dense + Sigmoid layers

## Limitations

- AI only learns from random games, not optimal
- No guarantee AI always wins
- Training time depends on number of games and epochs

