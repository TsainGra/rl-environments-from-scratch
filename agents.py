import random
from collections import defaultdict


class QLearningAgent:
    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.2,
    ):
        self.q = defaultdict(lambda: {-1: 0.0, +1: 0.0})

        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon

    def choose_action(self, state):
        # Explore sometimes
        if random.random() < self.epsilon:
            return random.choice([-1, +1])

        # Otherwise choose the action with the highest Q-value
        return max(self.q[state], key=self.q[state].get)

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q[state][action]

        if done:
            target = reward
        else:
            best_future_q = max(self.q[next_state].values())
            target = reward + self.gamma * best_future_q

        self.q[state][action] += self.lr * (target - current_q)
