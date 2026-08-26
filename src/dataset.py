import torch


class LanguageModelDataset:

    def __init__(
        self,
        text,
        tokenizer,
        block_size=128,
        train_ratio=0.9
    ):
        self.block_size = block_size

        # Convert entire text into token IDs
        encoded = tokenizer.encode(text)

        self.data = torch.tensor(
            encoded,
            dtype=torch.long
        )

        # Train / validation split
        split_index = int(train_ratio * len(self.data))

        self.train_data = self.data[:split_index]
        self.val_data = self.data[split_index:]

    def get_batch(self, split, batch_size):

        if split == "train":
            data = self.train_data

        elif split == "val":
            data = self.val_data

        else:
            raise ValueError(
                "split must be either 'train' or 'val'"
            )

        # Random starting positions
        max_start = len(data) - self.block_size - 1

        indices = torch.randint(
            0,
            max_start + 1,
            (batch_size,)
        )

        # Create input sequences
        x = torch.stack([
            data[i:i + self.block_size]
            for i in indices
        ])

        # Create target sequences
        y = torch.stack([
            data[i + 1:i + self.block_size + 1]
            for i in indices
        ])

        return x, y