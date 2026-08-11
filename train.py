from agents import QLearningAgent
from environments import NumberLineEnv

env = NumberLineEnv()
agent = QLearningAgent()

for episode in range(1000):
    obs = env.reset()
    state = obs["position"]

    done = False

    while not done:
        # Agent chooses action
        action = agent.choose_action(state)

        # Environment applies action and returns what happened
        next_obs, reward, done, info = env.step(action)
        next_state = next_obs["position"]

        # Update Q-value for the state/action we just experienced
        agent.learn(
            state=state, action=action, reward=reward, next_state=next_state, done=done
        )

        # Continue from new state
        state = next_state

    # Explore less as agent becomes more experienced
    agent.epsilon = max(0.01, agent.epsilon * 0.995)

print("Learned Q values:")

for state in sorted(agent.q):
    print(state, dict(agent.q[state]))
