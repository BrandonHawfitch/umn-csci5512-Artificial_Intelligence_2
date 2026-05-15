from common import *

def mdpPI(reward: float, discount: float):
    if discount > 1 or discount < 0:
        raise ValueError("Invalid discount value")
    
    states = STATES
    nonterminal_states = getNonterminalStates()
    actions = getAllActions()
    error_threshold = 0.001
    state_values = {s:0 for s in states}
    policy = {s:getRandomAction() for s in states}

    def actionValue(state: tuple[int,int], action: Action) -> float:
        transition = getTransition(state, action)
        rewards = {s:getReward(reward, s) for s in states}
        returns = {s:discount * state_values[s] for s in states}
        values = {s:rewards[s] + returns[s] for s in states}
        weighted_values = {s:transition[s] * values[s] for s in states}
        expected_value = sum(weighted_values.values())

        return expected_value

    def evaluation():
        while True:
            delta = 0
            for state in nonterminal_states:
                v = state_values[state]
                state_values[state] = actionValue(state, policy[state])
                difference = abs(v - state_values[state])
                delta = max(delta, difference)
            if delta < error_threshold:
                break
    def improvement() -> bool: # returns true if the policy is unchanged after improvement IE stable
        policy_stable = True
        for state in nonterminal_states:
            old_action = policy[state]
            action_values = {a:actionValue(state,a) for a in actions}
            best_action = max(action_values, key=action_values.get)
            policy[state] = best_action
            if old_action != best_action:
                policy_stable = False
        return policy_stable

    while True:
        evaluation()
        if improvement(): break

    printStateValueSolution(state_values, policy)

runAlgorithm(mdpPI)