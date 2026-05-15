from enum import Enum
from itertools import product
from random import choice
from datetime import datetime
import numpy as np
import sys

# The rewards that agent receives when moving to a non-terminal state
r1 = -2
r2 = -0.2
r3 = -0.01

# The set of actions A up, down, left, right
class Action(Enum):
    LEFT = 0
    UP = 1
    RIGHT = 2
    DOWN = 3

def getAllActions():
    return list(Action)

def getRandomAction():
    return choice(getAllActions())

# The set of states S / the empty squares except (2,2) which is not a valid state
# Each state is represented as a tuple in (column, row) format for
STATES = list(product(range(1,5),range(1,4)))
STATES.remove((2,2))

def getNonterminalStates():
    return [s for s in STATES if not isTerminal(s)]

# The transition probability model, as defined by figure 1(b)
# P(s'|s,a)
# Returns a probability distribution over the state space in the form of a
# dictionary mapping states to their probability of occurring
def getTransition(current_state: tuple[int, int], action: Action):
    state = np.array(current_state)

    movement_vectors = np.asarray([(-1,0),(0,1),(1,0),(0,-1)])
    target_movement = movement_vectors[action.value]
    unintended_movement = [movement_vectors[action.value - 1], movement_vectors[(action.value + 1) % len(Action)]]
    target_state = tuple(state + target_movement)
    unintendend_states = [tuple(state + u_m) for u_m in unintended_movement]
    
    result = {s:0 for s in STATES}

    if target_state in result:
        result[target_state] += 0.8
    else:
        result[current_state] += 0.8

    for u_s in unintendend_states:
        if u_s in result:
            result[u_s] += 0.1
        else:
            result[current_state] += 0.1
    return result

# The reward function defines the reward gained by taking a given action in a given state,
# resulting in a new state
# Returns a single number value representing the reward
def getReward(r: float, new_state: tuple[int, int]):
    if new_state == (4,3):
        return 1
    elif new_state == (4,2):
        return -1
    else:
        return r

# Returns true if the provided state is terminal, false otherwise
def isTerminal(state: tuple[int, int]):
    return state == (4,3) or state == (4,2)

# Prints a table of each nonterminal state, its value, and recommended action
def printStateValueSolution(state_values: dict[tuple[int, int], int], policy: dict[tuple[int, int], Action]):
    print("STATE\tSTATE-VALUE\tPOLICY")
    for state in getNonterminalStates():
        print(f'{state}\t{round(state_values[state],4)}\t\t{policy[state].name}')

def printActionValueSolution(action_values: dict[tuple[tuple[int,int],Action],int], policy: dict[tuple[int, int], dict[Action,float]]):
    print("STATE\t\t\t\tACTION-VALUE\t\t\t\t\tPOLICY")
    for state in getNonterminalStates():
        action_value_string = ''
        for action in getAllActions():
            action_value_string += f'{action.name} {round(action_values[(state, action)],3)}\t'
        policy_action = max(policy[state], key=policy[state].get)
        print(f'{state}\t{action_value_string}\t{policy_action.name}')

def runAlgorithm(algorithm):
    params = sys.argv[1:]
    params = list(map(float,params))
    if len(params) > 0:
        now = datetime.now()
        algorithm(*params)
        after = datetime.now()
        elapsed = after - now
        print(elapsed.microseconds)