class NumberLineEnv:
    def __init__(self):
        self.goal = 3
        self.max_steps = 10
        self.reset()

    def reset(self):
        self.position = 0
        self.steps = 0
        return self.observe()

    def observe(self):
        return {
            "position": self.position,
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

        self.position += action
        self.steps += 1

        success = self.position == self.goal
        timeout = self.steps >= self.max_steps

        reward = self.grade(success)

        done = success or timeout

        return self.observe(), reward, done, {"success": success, "steps": self.steps}

    def grade(self, success):
        if success:
            return 1.0

        return -0.01
