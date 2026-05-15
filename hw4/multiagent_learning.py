import numpy as np
import random
from tabulate import tabulate

pd_reward_matrix = np.array([[(1,1),(5,0)],[(0,5),(3,3)]]) # Prisoner's dilemma
ch_reward_matrix = np.array([[(3,3),(1.5,3.5)],[(3.5,1.5),(1,1)]]) # Chicken
mc_reward_matrix = np.array([[(3,2),(0,0)],[(0,0),(2,3)]]) # Movie coordination
co_reward_matrix = np.array([[(3,3),(2,2)],[(0,0),(3,3)]]) # Collaboration

games = {"Prisoner's Dilemma": pd_reward_matrix, "Chicken": ch_reward_matrix, "Movie Coordination": mc_reward_matrix, "Coordination": co_reward_matrix}

num_actions = 2
round_limit = 100

class Round:
    p1_action: int
    p2_action: int
    p1_reward: int
    p2_reward: int

    def __init__(self, p1_action, p2_action, p1_reward, p2_reward) -> None:
        self.p1_action = p1_action
        self.p2_action = p2_action
        self.p1_reward = p1_reward
        self.p2_reward = p2_reward

def get_result(p1a, p2a, game) -> Round:
    p1r, p2r = game[p1a,p2a]
    return Round(p1a,p2a,p1r,p2r)

class Strategy:
    reward_matrix = None
    player_index = 0 # Denotes if the player is player 1 or 2, row or column, dim 0 or 1
    opponent_index = 1 

    def __init__(self, reward_matrix, player_index) -> None:
        self.player_index = player_index
        self.opponent_index = 1 - player_index
        self.reward_matrix = reward_matrix
    def get_action(self):
        pass
    def process_round(self, round: Round):
        return

class TitForTat(Strategy):
    opponent_last_action = None

    def get_action(self):
        if self.opponent_last_action == None:
            return random.choice(range(num_actions)) 
        else:
            return self.opponent_last_action
    
    def process_round(self, round: Round):
        self.opponent_last_action = round.p2_action

class FictitiousPlay(Strategy):
    opponent_strategy = np.array([1/num_actions for _ in range(num_actions)])
    # opponent_strategy = np.array([0, 1])
    rounds_completed = 0        

    def __init__(self, reward_matrix, player_index) -> None:
        super().__init__(reward_matrix, player_index)
        self.opponent_action_count = {a:0 for a in range(num_actions)}

    def get_action(self):
        strategy_shape = (2,1) if self.player_index == 0 else (2,1,1)
        opponent_strategy = self.opponent_strategy.reshape(strategy_shape)
        weighted_values = np.multiply(self.reward_matrix, opponent_strategy) # Expected value of reward matrix based on belief of opponent's strategy
        expected_rewards = np.sum(weighted_values, axis=self.opponent_index) # Marginalize over opponent's actions
        my_expected_rewards = expected_rewards[:,self.player_index] # Expected reward matrix for self
        best_action = np.argmax(my_expected_rewards) # Best action for self to take, given expected outcomes of opponent's strategy
        return best_action
    
    def process_round(self, round: Round):
        self.rounds_completed += 1
        self.opponent_action_count[round.p2_action if self.player_index == 0 else round.p1_action] += 1
        self.opponent_strategy = np.array([n/self.rounds_completed for n in self.opponent_action_count.values()])        
        
class Bully(Strategy):   
    def get_action(self):
        opponent_rewards = self.reward_matrix[:,:,self.opponent_index]
        opponent_best_responses = np.argmax(opponent_rewards, axis=self.opponent_index, keepdims=True)
        my_rewards = self.reward_matrix[:,:,self.player_index]
        my_rewards_from_responses = np.take_along_axis(my_rewards, opponent_best_responses, self.opponent_index)
        best_action = np.argmax(my_rewards_from_responses)
        return best_action
    
class Godfather(Strategy):
    targetable_pairs = []
    vengeance = False
    opponent_last_action = None

    def __init__(self, reward_matrix, player_index) -> None:
        super().__init__(reward_matrix, player_index)

        # Calculate self security value
        my_rewards = self.reward_matrix[:,:,self.player_index]
        my_min = np.min(my_rewards, axis=self.opponent_index)
        my_security_value = np.max(my_min)

        # Calculate opponent's security value
        opponent_rewards = self.reward_matrix[:,:,self.opponent_index]
        opponent_min = np.min(opponent_rewards, axis=self.player_index)
        opponent_security_value = np.max(opponent_min)

        # Determine targetable pairs
        for my_a in range(num_actions):
            for op_a in range(num_actions):
                
                my_a_rewards = np.take(self.reward_matrix,my_a,axis=self.player_index)
                rewards = my_a_rewards[op_a]
                if rewards[self.player_index] > my_security_value and rewards[self.opponent_index] > opponent_security_value:
                    actions = [None] * num_actions
                    actions[self.player_index] = my_a
                    actions[self.opponent_index] = op_a
                    self.targetable_pairs.append(actions)     

    def get_action(self):
        if self.vengeance:
            opponent_rewards = self.reward_matrix[:,:,self.opponent_index]
            opponent_max = np.max(opponent_rewards, axis=self.opponent_index)
            return np.argmin(opponent_max)
        elif self.opponent_last_action == None:
            return random.choice(self.targetable_pairs)[self.player_index]
        else:
            for actions in self.targetable_pairs:
                if actions[1] == self.opponent_last_action:
                    return actions[0]

    # Determine if opponent's last action was within the targetable pairs, and if not,
    # Commence vengeance
    def process_round(self, round: Round):
        self.opponent_last_action = round.p2_action if self.player_index == 0 else round.p1_action
        allowable_actions = np.take(np.array(self.targetable_pairs), self.opponent_index, axis=self.player_index)
        if self.opponent_last_action not in allowable_actions:
            self.vengeance = True

strategies = [TitForTat, FictitiousPlay, Bully, Godfather]

def output_table(table, game_title):
    headers = ["Tit-for-tat", "Fictitious Play", "Bully", "Godfather"]
    tabulated = tabulate(table, headers=headers)
    print("Game: " + game_title)
    print(tabulated)
    print()

def play_games():
    for game_pair in games.items():
        game = game_pair[1]
        average_rewards = []
        for i in range(len(strategies)):            
            row_averages = []
            for j in range(len(strategies)):
                player_1 = strategies[i](game, 0)
                player_2 = strategies[j](game, 1)
                average_reward = play_game(player_1, player_2, game)
                row_averages.append(average_reward)
            average_rewards.append(row_averages)
        output_table(np.array(average_rewards), game_pair[0])


def play_game(p1: Strategy, p2: Strategy, game):
    history = []
    p1_cum_reward = 0
    p2_cum_reward = 0
    for _ in range(round_limit):
        p1a = p1.get_action()
        p2a = p2.get_action()
        round_result = get_result(p1a, p2a, game)
        history.append(round_result)
        p1_cum_reward += round_result.p1_reward
        p2_cum_reward += round_result.p2_reward
        p1.process_round(round_result)
        p2.process_round(round_result)
    p1_mean = p1_cum_reward / round_limit
    p2_mean = p2_cum_reward / round_limit
    return (p1_mean, p2_mean)

play_games()