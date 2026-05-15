from common import *
from random import choices, shuffle, choice

def mdpMC(reward: float, discount: float, epsilon: float):
    if discount > 1 or discount < 0:
        raise ValueError("Invalid discount value")
    if  epsilon > 1 or epsilon < 0:
        raise ValueError("Invalid epsilon value")
    
    states = STATES
    actions = getAllActions()
    policy = {s:{a:1/len(actions) for a in actions} for s in states}
    action_values = {(s,a):0 for s in states for a in actions}
    returns = {(s,a):[] for s in states for a in actions}
    episodes = []

    def getActionFromPolicy(policy, state):
        actions = list(policy[state].keys())
        probabilities = list(policy[state].values())
        return choices(actions, probabilities)[0]

    class Episode:
        slices = []

        def getEpisode():  
            first_state = (1,1)
            first_action = getActionFromPolicy(policy, first_state)
            start = Episode.Slice(0, first_state,first_action)
            slices = [start]

            while True:
                last_state = slices[-1].state
                last_action = slices[-1].action
                new_state = Episode.getResult(last_state, last_action)
                r = getReward(reward, new_state)
                new_slice = Episode.Slice(len(slices), new_state, r=r)

                if not isTerminal(new_state):
                    new_action = getActionFromPolicy(policy, new_state)
                    new_slice.action = new_action
                    slices.append(new_slice)
                else:
                    slices.append(new_slice)
                    break

            episode = Episode()
            episode.slices = slices
            return episode

        def getResult(state: tuple[int, int], action: Action):
            transition = getTransition(state, action)
            potential_states = {s:p for (s,p) in transition.items() if p > 0}
            new_state = choices(list(potential_states.keys()), list(potential_states.values()))[0]
            return new_state
        
        def isFirstVisit(self, slice):
            s = slice.state
            a = slice.action
            t = slice.timestep

            for i in range(len(self.slices)-1):
                slice_i = self.slices[i]
                if slice_i.action == a and slice_i.state == s:
                    return t == i

        class Slice:
            timestep: int
            state: tuple[int, int]
            action: Action
            reward: float

            def __init__(self, t, s, a = None, r = None) -> None:
                self.timestep = t
                self.state = s
                self.action = a
                self.reward = r

    while len(episodes) < 1000:
        episode = Episode.getEpisode()
        episodes.append(episode)
        slices = episode.slices
        g = 0

        for t in reversed(range(0,len(slices)-1)):
            g = (discount * g) + slices[t+1].reward
            current_slice = slices[t]
            a = current_slice.action
            s = current_slice.state
            if episode.isFirstVisit(current_slice):
                returns[(s,a)].append(g)
                action_values[(s,a)] = sum(returns[(s,a)]) / len(returns[(s,a)])
                state_actions = {act:prob for ((sta, act),prob) in action_values.items() if sta == s}
                best_actions = []
                m = float('-inf')
                for act,prob in state_actions.items():
                    if prob > m:
                        best_actions.clear()
                        m = prob
                    if prob == m:
                        best_actions.append(act)

                best_action = choice(best_actions)
                num_actions = len(actions)
                for action in actions:
                    if action == best_action:
                        policy[s][action] = 1 - epsilon + epsilon/num_actions
                    else:
                        policy[s][action] = epsilon/num_actions

    printActionValueSolution(action_values, policy)
    
runAlgorithm(mdpMC)