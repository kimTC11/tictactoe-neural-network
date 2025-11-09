#!/usr/bin/env python3
"""
Simple CSV MLP demo without pandas dependency
"""

import numpy as np
from network import train, predict
from dense import Dense
from activations import Sigmoid
from losses import mse, mse_prime
import random

class SimpleTicTacToe:
    def __init__(self):
        self.board = np.zeros(9)
    
    def reset(self):
        self.board = np.zeros(9)
    
    def make_move(self, pos, player):
        if 0 <= pos <= 8 and self.board[pos] == 0:
            self.board[pos] = player
            return True
        return False
    
    def get_available(self):
        return [i for i in range(9) if self.board[i] == 0]
    
    def get_state_18(self):
        """18-feature state: 9 for X, 9 for O"""
        x_pos = (self.board == 1).astype(float)
        o_pos = (self.board == -1).astype(float)
        return np.concatenate([x_pos, o_pos]).reshape(18, 1)
    
    def check_winner(self):
        wins = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]]
        for w in wins:
            if self.board[w[0]] == self.board[w[1]] == self.board[w[2]] != 0:
                return self.board[w[0]]
        return 0 if 0 not in self.board else None
    
    def display(self):
        symbols = {0: '.', 1: 'X', -1: 'O'}
        print()
        for i in range(3):
            row = [symbols[int(self.board[i*3 + j])] for j in range(3)]
            print("  " + " | ".join(row))
            if i < 2:
                print("  ---------")
        print()


def load_csv_simple(csv_file='tictactoe_games.csv', max_samples=3000):
    """Load CSV without pandas"""
    print(f"Loading from {csv_file} (max {max_samples} samples)...")
    
    x_data, y_data = [], []
    samples = 0
    
    try:
        with open(csv_file, 'r') as f:
            lines = f.readlines()
            
        # Skip header
        for line in lines[1:]:
            if samples >= max_samples:
                break
                
            parts = line.strip().split(',')
            if len(parts) < 2:
                continue
                
            winner = parts[0]  # 'X', 'O', or 'D'
            moves = parts[1:]  # Move list
            
            # Parse moves
            game = SimpleTicTacToe()
            move_positions = []
            
            for move_str in moves:
                if move_str == '---' or move_str == '':
                    break
                try:
                    row, col = map(int, move_str.split('-'))
                    move_positions.append(row * 3 + col)
                except:
                    break
            
            # Process X moves (indices 0, 2, 4...)
            for i in range(0, len(move_positions), 2):
                if i >= len(move_positions):
                    break
                    
                # Current state before X move
                state = game.get_state_18()
                
                # Create target
                target = np.full((9, 1), 0.1)
                move_pos = move_positions[i]
                
                if 0 <= move_pos <= 8:
                    # Set target based on winner
                    if winner == 'X':
                        target[move_pos] = 0.85
                    elif winner == 'O':
                        target[move_pos] = 0.3
                    else:  # Draw
                        target[move_pos] = 0.6
                    
                    x_data.append(state)
                    y_data.append(target)
                    samples += 1
                
                # Execute moves
                if 0 <= move_pos <= 8:
                    game.make_move(move_pos, 1)  # X move
                if i + 1 < len(move_positions):
                    next_pos = move_positions[i + 1]
                    if 0 <= next_pos <= 8:
                        game.make_move(next_pos, -1)  # O move
                        
    except FileNotFoundError:
        print(f"❌ File {csv_file} not found!")
        return [], []
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return [], []
    
    print(f"✓ Loaded {len(x_data)} training samples")
    return x_data, y_data


def create_simple_mlp():
    """Simple MLP: 18->32->32->9"""
    return [
        Dense(18, 32), Sigmoid(),
        Dense(32, 32), Sigmoid(), 
        Dense(32, 9), Sigmoid()
    ]


def ai_move_simple(network, game):
    """Simple AI move selection"""
    state = game.get_state_18()
    output = predict(network, state).flatten()
    
    available = game.get_available()
    if not available:
        return None
        
    # Choose best available move
    best_move = max(available, key=lambda x: output[x])
    return best_move


def quick_demo():
    """Quick demo with CSV training"""
    print("\n" + "="*50)
    print("SIMPLE TIC-TAC-TOE MLP (CSV Training)")
    print("="*50)
    
    # Create network
    network = create_simple_mlp()
    print("✓ Created MLP (18->32->32->9)")
    
    # Load and train
    x_train, y_train = load_csv_simple('tictactoe_games.csv', max_samples=3000)
    
    if len(x_train) == 0:
        print("⚠️  No CSV data found. Using random training...")
        # Fallback: generate some random data
        x_train, y_train = generate_random_data(1000)
    
    print(f"Training with {len(x_train)} samples...")
    train(network, mse, mse_prime, x_train, y_train, 
          epochs=25, learning_rate=0.01, verbose=True)
    
    print("\n✓ Training completed!")
    
    # Test game
    test_ai_performance(network)
    
    # Play games
    print("\n" + "="*40)
    print("READY TO PLAY!")
    print("="*40)
    
    while True:
        try:
            play_simple_game(network)
            again = input("Play again? (y/n): ").strip().lower()
            if again != 'y':
                break
        except KeyboardInterrupt:
            print("\nBye!")
            break


def generate_random_data(num_samples):
    """Fallback: generate random training data"""
    print("Generating random training data...")
    x_data, y_data = [], []
    
    for _ in range(num_samples):
        game = SimpleTicTacToe()
        
        # Random game
        for _ in range(random.randint(3, 8)):
            available = game.get_available()
            if not available:
                break
            move = random.choice(available)
            player = 1 if len([x for x in game.board if x != 0]) % 2 == 0 else -1
            
            if player == 1:  # Save X moves
                state = game.get_state_18()
                target = np.full((9, 1), 0.1)
                target[move] = 0.7
                x_data.append(state)
                y_data.append(target)
            
            game.make_move(move, player)
    
    return x_data, y_data


def test_ai_performance(network):
    """Quick performance test"""
    print("\n--- Performance Test ---")
    wins = {'AI': 0, 'Random': 0, 'Draw': 0}
    
    for _ in range(50):
        game = SimpleTicTacToe()
        player = 1
        
        while game.check_winner() is None:
            available = game.get_available()
            if not available:
                break
            
            if player == 1:  # AI
                move = ai_move_simple(network, game)
                if move is None:
                    break
            else:  # Random
                move = random.choice(available)
            
            game.make_move(move, player)
            player *= -1
        
        winner = game.check_winner()
        if winner == 1:
            wins['AI'] += 1
        elif winner == -1:
            wins['Random'] += 1
        else:
            wins['Draw'] += 1
    
    total = sum(wins.values())
    print(f"AI: {wins['AI']}/{total} ({wins['AI']/total*100:.1f}%)")
    print(f"Random: {wins['Random']}/{total} ({wins['Random']/total*100:.1f}%)")
    print(f"Draw: {wins['Draw']}/{total} ({wins['Draw']/total*100:.1f}%)")


def play_simple_game(network):
    """Simple game interface"""
    game = SimpleTicTacToe()
    
    print("\n" + "="*40)
    print("You: X (go first) | AI: O")
    print("Positions:")
    print("  0 | 1 | 2")
    print("  ---------") 
    print("  3 | 4 | 5")
    print("  ---------")
    print("  6 | 7 | 8")
    print("="*40)
    
    game.display()
    
    while True:
        # Player turn
        available = game.get_available()
        if not available:
            break
        
        while True:
            try:
                move = int(input(f"Your move {available}: "))
                if move in available:
                    break
                print("❌ Invalid position!")
            except (ValueError, KeyboardInterrupt):
                print("❌ Enter number 0-8")
        
        game.make_move(move, 1)
        game.display()
        
        winner = game.check_winner()
        if winner is not None:
            break
        
        # AI turn  
        available = game.get_available()
        if not available:
            break
            
        ai_pos = ai_move_simple(network, game)
        print(f"AI chooses: {ai_pos}")
        
        game.make_move(ai_pos, -1)
        game.display()
        
        winner = game.check_winner()
        if winner is not None:
            break
    
    # Results
    print("="*40)
    if winner == 1:
        print("🎉 YOU WIN! 🎉")
    elif winner == -1:
        print("🤖 AI WINS! 🤖")
    else:
        print("🤝 DRAW! 🤝")
    print("="*40)


if __name__ == "__main__":
    quick_demo()