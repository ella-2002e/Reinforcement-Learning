import numpy as np
class Agent:
    """
    Base RL agent class for Q-Learning and SARSA.
    Args:
        env (gym.Env): The environment to train in.
        gamma (float): Discount factor for future rewards.
        alpha (float): Learning rate.
        epsilon (float): Exploration rate.
        epsilon_decay (float): Decay factor for epsilon.
        episodes (int): Number of training episodes.
    """
    def __init__(self, env, gamma=0.75, alpha=0.1, epsilon=1.0, epsilon_decay=0.99, episodes=2000):
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.episodes = episodes
        self.q_table = np.zeros((*self.env.observation_space.nvec, self.env.action_space.n))
    def choose_action(self, state):
        """
        Select an action using epsilon-greedy policy.
        Args:
            state (tuple): The current environment state
        Returns:
            int: The action chosen by the agent.
        """
        rand = np.random.random()
        ns, ew, light = state
        if rand < self.epsilon:
            return self.env.action_space.sample()
        else:
            # return np.argmax(self.q_table[state])
            return np.argmax(self.q_table[ns, ew, light, :])
        
class QLearningAgent(Agent):
    """Q-Learning agent implementing the off-policy TD control."""
    def train(self):
        """
        Train the agent over a fixed number of episodes using the Q-Learning algorithm.
        Note: After training, set epsilon to 0 to deploy the learned policy without further exploration.
        Returns:
            None
        """
        self.episode_rewards = []
        self.epsilon_values = []

        for _ in range(self.episodes):
            total_reward = 0
            s = self.env.reset()
            done = False
            truncated = False
            while True:
                action = self.choose_action(s)
                next_state, reward, done, truncated, info = self.env.step(action)
                self.q_table[s][action] += self.alpha * (reward + self.gamma * np.max(self.q_table[next_state]) * (not done) - self.q_table[s][action])
                s = next_state
                total_reward += reward
                if done or truncated:
                    break

            self.episode_rewards.append(total_reward)
            self.epsilon_values.append(self.epsilon)
            self.epsilon = self.epsilon * self.epsilon_decay
        self.epsilon = 0

class SARSAgent(Agent):
    """SARSA agent implementing the on-policy TD control."""
    def train(self):
        """
        Train the agent over a fixed number of episodes using the SARSA algorithm.
        Note: After training, set epsilon to 0 to deploy the learned policy without further exploration.
        Returns:
            None
        """

        self.episode_rewards = []
        self.epsilon_values = []
        
        for _ in range(self.episodes):
            s = self.env.reset()
            action = self.choose_action(s)
            total_reward = 0
            while True:
                next_state, reward, done, truncated, info = self.env.step(action)
                next_action = self.choose_action(next_state)
                self.q_table[s][action] += self.alpha * (reward + self.gamma * self.q_table[next_state][next_action] * (not done) - self.q_table[s][action])
                s = next_state
                action = next_action
                total_reward += reward
                if done or truncated:
                    break
            
            self.episode_rewards.append(total_reward)
            self.epsilon_values.append(self.epsilon)

            self.epsilon = self.epsilon * self.epsilon_decay

        self.epsilon = 0

                



        pass












