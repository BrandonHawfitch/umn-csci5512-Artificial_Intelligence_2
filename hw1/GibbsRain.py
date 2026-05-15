import random
import sys

# State is represented as an array of boolean values
# The index of each value represents a random variable,
# The order of which is:
# Cloudy, Sprinkler, Rain, Wet Grass [C,S,R,W]


# Indices of variables identified as evidence
evidence_indices = [1,3]
# Nonevidence variables
nonevidence_indices = [0,2]
# Query indices
query_index = 2

state = [True,True,True,True]

def getProbability(query_index, state):
    if query_index == 0:
        if state[2] == True:
            return 0.44
        else:
            return 0.48
    elif query_index == 2:
        if state[0] == True:
            return 0.815
        else:
            return 0.215


def gibbs():
    num_steps = int(sys.argv[1])
    query_count = 0
    for _ in range(num_steps):
        random_variable_index = random.choice(nonevidence_indices)
        random_variable_probability = getProbability(random_variable_index, state)
        random_varable_result = random.random() <= random_variable_probability
        state[random_variable_index] = random_varable_result
        if state[query_index]:
            query_count += 1
    return query_count / num_steps

print(gibbs())
