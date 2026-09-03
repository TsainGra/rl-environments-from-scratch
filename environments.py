class NumberLineEnv:
    def __init__(self):
        self.goal = 3
        self.max_steps = 10
        self.reset()

    def reset(self):
        self.state = 0
        self.steps = 0
        return self.observe()

    def observe(self):
        return {
            "state": self.state,
            "goal": self.goal,
        }

    def step(self, action):
        """
        action:
            -1 = move left
            +1 = move right
        """

        if action not in (1, -1):
            raise ValueError("action must be -1 or 1")

        self.state += action
        self.steps += 1

        success = self.state == self.goal
        timeout = self.steps >= self.max_steps

        reward = self.grade(success)

        done = success or timeout

        return self.observe(), reward, done, {"success": success, "steps": self.steps}

    def grade(self, success):
        if success:
            return 1.0

        return -0.01


class KeyDoorEnv:
    def __init__(self):
        self.goal = ((3, 6), True)
        self.max_steps = 50
        self.reset()

    def reset(self):
        self.grid = [
            "########",
            "#A..K..#",
            "#..##..#",
            "#.....D#",
            "########",
        ]
        self.state = ((1, 1), False)
        self.steps = 0
        return self.observe()

    def observe(self):
        return {"state": self.state, "goal": self.goal}

    def step(self, action):
        """
        action:
            0 = UP
            1 = DOWN
            2 = LEFT
            3 = RIGHT
        """
        if action not in (0, 1, 2, 3):
            raise ValueError("action must be 0, 1, 2, 3")

        new_row, new_col = self.state[0]
        has_key = self.state[1]
        match action:
            case 0:
                new_row -= 1
            case 1:
                new_row += 1
            case 2:
                new_col -= 1
            case 3:
                new_col += 1

        match self.grid[new_row][new_col]:
            case "#":
                new_row, new_col = self.state[0]
            case "K":
                has_key = True
            case "D":
                if not has_key:
                    new_row, new_col = self.state[0]

        self.state = ((new_row, new_col), has_key)
        self.steps += 1
        success = self.state == self.goal
        timeout = self.steps >= self.max_steps

        reward = self.grade(success)

        done = success or timeout

        return self.observe(), reward, done, {"success": success, "steps": self.steps}

    def grade(self, success):
        if success:
            return 1.0
        return -0.01
