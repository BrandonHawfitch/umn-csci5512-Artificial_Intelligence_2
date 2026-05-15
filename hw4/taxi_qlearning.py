import gymnasium as gym
from common import *

def taxi_qlearning(epsilon: float, alpha: float, gamma: float):
    env = gym.make("Taxi-v3", render_mode="ansi")
    episode_limit = 400
    q_vals, policy = initialize_dicts(env)
    episodes = 0
    rewards = []

    while True: # Episode loop
        current_state, info = env.reset()

        steps = 0
        total_reward = 0
        while True: # Step loop
            action = get_action_from_e_greedy(q_vals, current_state, epsilon, env)
            # Take new action to obtain next state and reward
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            # Perform QLearning policy evaluation to improve accuracy of q_vals
            last_q = q_vals[current_state][action]
            best_action = get_best_action(q_vals, next_state)
            predicted_q = gamma * q_vals[next_state][best_action]
            difference = predicted_q - last_q
            q_vals[current_state][action] = last_q + alpha * (reward + difference)

            # End the episode if a terminal state is encountered
            if terminated or truncated:
                break
            else:
                current_state = next_state

        rewards.append(total_reward)
        episodes += 1
        epsilon = pow(epsilon, 1 + (episodes / episode_limit))

        if optimize_policy(q_vals, policy, env) or episodes > episode_limit:
            break
    
    env.close()
    dump_pickles(q_vals, policy, "qlearning")
    plot_graph(episodes, rewards, "qlearning", env)

run_algorithm(taxi_qlearning)