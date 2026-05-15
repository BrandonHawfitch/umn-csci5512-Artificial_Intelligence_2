import gymnasium as gym
from common import *

def taxi_sarsa(epsilon: float, alpha: float, gamma: float):       
    env = gym.make("Taxi-v3", render_mode="ansi")
    episode_limit = 400
    q_vals, policy = initialize_dicts(env)
    episodes = 0
    rewards = []

    while True: # Episode loop
        current_state, info = env.reset()
        current_action = get_action_from_e_greedy(q_vals, current_state, epsilon, env)

        steps = 0
        total_reward = 0
        while True: # Step loop
            # Take new action to obtain next state and reward
            next_state, reward, terminated, truncated, info = env.step(current_action)
            total_reward += reward
            steps += 1
            # Choose next action for evaluation
            next_action = get_action_from_e_greedy(q_vals, next_state, epsilon, env)

            # Perform SARSA policy evaluation in to improve accuracy of q_vals
            last_q = q_vals[current_state][current_action]
            predicted_q = gamma * q_vals[next_state][next_action]
            difference = predicted_q - last_q
            q_vals[current_state][current_action] = last_q + alpha * (reward + difference)

            # End the episode if a terminal state is encountered
            if terminated or truncated:
                break
            else:
                current_state = next_state
                current_action = next_action
                    
        rewards.append(total_reward)
        episodes += 1
        epsilon = pow(epsilon, 1 + (episodes / episode_limit))

        if optimize_policy(q_vals, policy, env) or episodes > episode_limit:
            break


    env.close()
    dump_pickles(q_vals, policy, "sarsa")
    plot_graph(episodes, rewards, "sarsa", env)

run_algorithm(taxi_sarsa)