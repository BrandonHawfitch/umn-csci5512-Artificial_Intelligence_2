import gymnasium as gym
import pickle

env = gym.make("Taxi-v3", render_mode="human")
observation, info = env.reset()
policy = pickle.load(open('sarsa_policy.pickle', "rb"))
q_vals = pickle.load(open('sarsa_q_vals.pickle', "rb"))

for _ in range(1000):
    # print(env.render())
    action = policy[observation]
    # print("Action ", action)
    print("Time ", _, " Action ", action)
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()

env.close()