import matplotlib.pyplot as plt
import numpy as np
import sys
import pickle
import random

def plot_graph(episodes, rewards, title, env):
    x = range(episodes)
    y = np.array(rewards)
    plt.xlabel("Episode number")
    plt.ylabel("Cumulative Reward")
    plt.title("Total Cumulative Reward over Episodes")

    r = get_random_performance(episodes, env)

    plt.plot(x,r)
    plt.plot(x,y)
    plt.savefig(title + "_total_reward")

def get_random_performance(episodes, env):
    rewards = []
    for _ in range(episodes):
        env.reset()
        total_reward = 0
        while True:
            random_action = env.action_space.sample()
            _, reward, terminated, truncated, _ = env.step(random_action)
            total_reward += reward
            if terminated or truncated:
                break
        rewards.append(total_reward)
    return rewards

def run_algorithm(algorithm):
    params = sys.argv[1:]
    params = list(map(float,params))
    if len(params) > 0:
        algorithm(*params)

def dump_pickles(q_vals, policy, title):
    pickle.dump(q_vals, open(title + '_q_vals.pickle', "wb"))
    pickle.dump(policy, open(title + '_policy.pickle', "wb"))

def initialize_dicts(env):
    q_vals = {}
    policy = {}
    for state in range(env.observation_space.n):
        # Initialize policy of all states to random actions
        policy[state] = env.action_space.sample()

        # Initialize all state-action values to 0
        q_vals[state] = {}
        for action in range(env.action_space.n):
            q_vals[state][action] = 0
    return (q_vals, policy)

def get_best_action(q_vals, state) -> int:
    action_values = q_vals[state]
    best_actions = []
    m = float('-inf')
    for act,val in action_values.items():
        if val > m:
            best_actions.clear()
            m = val
        if val == m:
            best_actions.append(act)

    best_action = random.choice(best_actions)
    return best_action

def get_action_from_e_greedy(q_vals, state, epsilon, env) -> int:       
    if random.random() <= epsilon:
        return env.action_space.sample()
    else:
        return get_best_action(q_vals, state)
    
# Optimizes the policy with regard to q values, thus making it greedy
# Is essentially policy improvement algorithm 
# Returns true if policy has stabilized
def optimize_policy(q_vals, policy, env) -> bool: 
    policy_stable = True
    for state in range(env.observation_space.n):
        old_action = policy[state]
        best_action = get_best_action(q_vals, state)
        policy[state] = best_action
        if old_action != best_action:
            policy_stable = False
    return policy_stable