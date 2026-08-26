from pathlib import Path

import torch

from tokenizer import CharacterTokenizer
from dataset import LanguageModelDataset
from model import GPTConfig, MiniGPT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BATCH_SIZE = 16

BLOCK_SIZE = 128

N_EMBD = 128

N_HEADS = 4

N_LAYERS = 4

DROPOUT = 0.1

LEARNING_RATE = 3e-4

MAX_ITERS = 3000

EVAL_INTERVAL = 300

EVAL_ITERS = 50


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT
    / "data"
    / "input.txt"
)

CHECKPOINT_DIR = (
    ROOT
    / "checkpoints"
)

CHECKPOINT_DIR.mkdir(
    exist_ok=True
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "best_model.pt"
)


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

torch.manual_seed(42)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

with open(
    DATA_PATH,
    "r",
    encoding="utf-8"
) as f:

    text = f.read()


print(
    "Dataset characters:",
    len(text)
)


# --------------------------------------------------
# Tokenizer
# --------------------------------------------------

tokenizer = CharacterTokenizer(
    text
)

print(
    "Vocabulary size:",
    tokenizer.vocab_size
)


# --------------------------------------------------
# Dataset
# --------------------------------------------------

dataset = LanguageModelDataset(
    text=text,
    tokenizer=tokenizer,
    block_size=BLOCK_SIZE
)


print(
    "Training tokens:",
    len(dataset.train_data)
)

print(
    "Validation tokens:",
    len(dataset.val_data)
)


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

config = GPTConfig(
    vocab_size=tokenizer.vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=N_EMBD,
    n_heads=N_HEADS,
    n_layers=N_LAYERS,
    dropout=DROPOUT
)


# --------------------------------------------------
# Create model
# --------------------------------------------------

model = MiniGPT(
    config
).to(device)


# Number of parameters
number_of_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(
    "Parameters:",
    f"{number_of_parameters:,}"
)


# --------------------------------------------------
# Optimizer
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# Evaluation function
# --------------------------------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(
            EVAL_ITERS
        )

        for k in range(EVAL_ITERS):

            x, y = dataset.get_batch(
                split,
                BATCH_SIZE
            )

            x = x.to(device)
            y = y.to(device)

            _, loss = model(
                x,
                y
            )

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# --------------------------------------------------
# Training
# --------------------------------------------------

best_val_loss = float("inf")

print("\nStarting training...\n")


for iteration in range(MAX_ITERS):

    # Evaluate periodically
    if (
        iteration % EVAL_INTERVAL == 0
        or iteration == MAX_ITERS - 1
    ):

        losses = estimate_loss()

        print(
            f"Step {iteration:4d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f}"
        )

        # Save best model
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "config":
                        config.__dict__,

                    "best_val_loss":
                        best_val_loss
                },
                BEST_CHECKPOINT
            )

            print(
                "  Saved best checkpoint."
            )

    # Get training batch
    x, y = dataset.get_batch(
        "train",
        BATCH_SIZE
    )

    x = x.to(device)
    y = y.to(device)

    # Forward pass
    _, loss = model(
        x,
        y
    )

    # Clear old gradients
    optimizer.zero_grad(
        set_to_none=True
    )

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()


print("\nTraining complete.")

print(
    "Best checkpoint:",
    BEST_CHECKPOINT
)



# Raw text → characters → token IDs → batches → embeddings → Transformer blocks → attention + FFN → logits → loss → backpropagation → weight updates → repeated training → checkpoint