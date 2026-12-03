# Header: A09, My Student ID: 100523557, others student ids 100538247, 100534304, 100539397

from a1_state import State


class Agent:

    def __init__(self, name="YOUR_GROUP", depth=3):
        self.name = name
        self.depth = depth
        self.modes = ["minimax", "alphabeta"]

        if depth < 1:
            raise ValueError("Depth must be at least 1")

    def __str__(self):
        return self.name

    def move_reward(self, state, move):
        # Calculate the cost and Hinger
        from a3_game import Hinger_Bonus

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

    def alphabeta(self, state, depth, maximising,
                  alpha=float("-inf"), beta=float("inf")):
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

                if not maximising:
                    reward = -reward

                future_reward = self.alphabeta(
                    new_state, depth - 1, not maximising,
                    alpha - reward, beta - reward
                )

                total_reward = reward + future_reward
                reward_list.append(total_reward)

                # Update alpha or beta
                if maximising:
                    alpha = max(alpha, total_reward)
                else:
                    beta = min(beta, total_reward)

                # Prune remaining branches
                if alpha >= beta:
                    break

            # Maximising player's turn
            if maximising:
                return max(reward_list)

            # Minimising player's turn
            else:
                return min(reward_list)

    def next_move(self, state, mode="alphabeta"):
        # Find and return the best legal move
        possible_moves = state.legal_moves()
        reward_dict = {}

        if mode not in self.modes:
            raise ValueError("Unknown mode: " + str(mode))

        if len(possible_moves) == 0:
            return None

        for p in possible_moves:
            new_state, reward = self.simulate_move(state, p)

            # Select the strategy
            if mode == "minimax":
                future_reward = self.minimax(
                    new_state, self.depth - 1, False
                )
            else:
                future_reward = self.alphabeta(
                    new_state, self.depth - 1, False
                )

            total_reward = reward + future_reward
            reward_dict[p] = total_reward

        return max(reward_dict, key=reward_dict.get)


# Keep the previous class name available for existing imports
MinimaxAgent = Agent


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

    # Create an agent
    ai = Agent("Test", 3)

    # Test move reward
    print(ai.move_reward(state, "G"))
    print("Maximising:", ai.evaluate(state, True))
    print("Minimising:", ai.evaluate(state, False))

    # Compare both strategies
    for depth in range(4):
        for maximising in [True, False]:
            minimax_score = ai.minimax(state, depth, maximising)
            alphabeta_score = ai.alphabeta(state, depth, maximising)
            print(depth, maximising, minimax_score, alphabeta_score)
            assert minimax_score == alphabeta_score

    minimax_move = ai.next_move(state, "minimax")
    alphabeta_move = ai.next_move(state, "alphabeta")
    print("Minimax move:", minimax_move)
    print("Alpha-beta move:", alphabeta_move)
    assert minimax_move == alphabeta_move
    assert minimax_move in state.legal_moves()

    empty_state = State([[0] * 5 for _ in range(5)])
    assert ai.next_move(empty_state) is None


if __name__ == "__main__":
    tester()




