from agents import QLearningAgent
from environments import KeyDoorEnv, NumberLineEnv
from metrics import Metrics

# env = NumberLineEnv()
# agent = QLearningAgent(actions=(-1, 1))
env = KeyDoorEnv()
agent = QLearningAgent(actions=(0, 1, 2, 3))
metrics = Metrics()

for episode in range(1000):
    obs = env.reset()
    state = obs["state"]

    done = False
    episode_return = 0
    episode_length = 0
    success = False

    while not done:
        # Agent chooses action
        action = agent.choose_action(state)

        # Environment applies action and returns what happened
        next_obs, reward, done, info = env.step(action)
        episode_length = info["steps"]
        success = info["success"]
        next_state = next_obs["state"]

        # Total reward during this episode
        episode_return += reward

        # Update Q-value for the state/action we just experienced
        agent.learn(
            state=state, action=action, reward=reward, next_state=next_state, done=done
        )

        # Continue from new state
        state = next_state

    # Explore less as agent becomes more experienced
    agent.epsilon = max(0.01, agent.epsilon * 0.995)

    metrics.log_episode(
        episode=episode,
        episode_return=episode_return,
        episode_length=episode_length,
        success=success,
        epsilon=agent.epsilon,
    )
metrics.close()

print("Learned Q values:")

for state in sorted(agent.q):
    print(state, dict(agent.q[state]))
