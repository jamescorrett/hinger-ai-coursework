# Header: A09, My Student ID: 100538247, others student ids 100523557, 100534304, 100539397

from a1_state import State
from a3_game import play, Hinger_Bonus


class MinimaxAgent:

    def __init__(self, name, depth):
        self.name = name
        self.depth = depth

    def move_reward(self, state, move):
        # Calculate the cost and Hinger
        cell = state.letter_to_cell(move)
        r = cell[0]
        c = cell[1]

        if state.is_hinger(r, c):
            return Hinger_Bonus - state.cost(r, c)
        else:
            return 0 - state.cost(r, c)

    def simulate_move(self, state, move):
        # Simulate a move and return the new state and reward
        reward = self.move_reward(state, move)
        new_state = state.copy()
        new_state.move(move)

        return new_state, reward

    def evaluate(self, state, maximising):
        # Evaluate the board at the depth limit
        possible_moves = state.legal_moves()
        reward_list = []

        for p in possible_moves:
            reward_list.append(self.move_reward(state, p))

        if len(reward_list) == 0:
            return 0
        else:
            result = max(reward_list)

            if maximising == True:
                return 0 + result
            else:
                return 0 - result

    def minimax(self, state, depth, maximising):
        # Base case
        possible_moves = state.legal_moves()

        if len(possible_moves) == 0:
            return 0

        reward_list = []

        if depth == 0:
            return self.evaluate(state, maximising)
        else:
            for p in possible_moves:
                new_state, reward = self.simulate_move(state, p)

                future_reward = self.minimax(
                    new_state, depth - 1, not maximising
                )

                if not maximising:
                    reward = -reward

                total_reward = reward + future_reward
                reward_list.append(total_reward)

            # Maximising player's turn
            if maximising:
                return max(reward_list)

            # Minimising player's turn
            else:
                return min(reward_list)

    def next_move(self, state):
        # Find and return the best legal move
        possible_moves = state.legal_moves()
        reward_dict = {}

        if len(possible_moves) == 0:
            return None

        for p in possible_moves:
            new_state, reward = self.simulate_move(state, p)

            future_reward = self.minimax(
                new_state, self.depth - 1, False
            )

            total_reward = reward + future_reward
            reward_dict[p] = total_reward

        return max(reward_dict, key=reward_dict.get)


def tester():
    # Create a test board
    grid = [
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ]

    state = State(grid)

    # Create a Minimax agent
    ai = MinimaxAgent("Test", 3)

    # Test move reward
    reward = ai.move_reward(state, "G")
    print(reward)

    print("Maximising:", ai.evaluate(state, True))
    print("Minimising:", ai.evaluate(state, False))

    for depth in range(4):
        print(depth, ai.minimax(state, depth, True))

    print("Best move:", ai.next_move(state))
def play_game():
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ]

    state = State(grid)
    ai = MinimaxAgent("Minimax", 3)

    play(state, None, ai)


if __name__ == "__main__":
    play_game()
