from torch.utils.tensorboard import SummaryWriter


class Metrics:
    def __init__(self, log_dir="runs/keydoorenv"):
        self.writer = SummaryWriter(log_dir)

    def log_episode(
        self,
        episode,
        episode_return,
        episode_length,
        success,
        epsilon,
    ):
        self.writer.add_scalars(
            "train",
            {
                "return": episode_return,
                "episode_length": episode_length,
                "success": int(success),
                "epsilon": epsilon,
            },
            episode,
        )

    def close(self):
        self.writer.close()
