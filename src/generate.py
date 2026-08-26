from pathlib import Path

import torch

from tokenizer import CharacterTokenizer
from model import GPTConfig, MiniGPT


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT
    / "data"
    / "input.txt"
)

CHECKPOINT_PATH = (
    ROOT
    / "checkpoints"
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


# --------------------------------------------------
# Load training text
# --------------------------------------------------

with open(
    DATA_PATH,
    "r",
    encoding="utf-8"
) as f:

    text = f.read()


# --------------------------------------------------
# Tokenizer
# --------------------------------------------------

tokenizer = CharacterTokenizer(
    text
)


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)


# --------------------------------------------------
# Recreate configuration
# --------------------------------------------------

config = GPTConfig(
    **checkpoint["config"]
)


# --------------------------------------------------
# Recreate model
# --------------------------------------------------

model = MiniGPT(
    config
).to(device)


# Load learned parameters
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


print(
    "Model loaded successfully."
)

print(
    "Validation loss:",
    checkpoint["best_val_loss"]
)


# --------------------------------------------------
# Prompt
# --------------------------------------------------

prompt = input(
    "\nEnter a prompt: "
)

if not prompt:
    prompt = "ROMEO:"


# --------------------------------------------------
# Encode prompt
# --------------------------------------------------

encoded_prompt = tokenizer.encode(
    prompt
)

input_tensor = torch.tensor(
    [encoded_prompt],
    dtype=torch.long,
    device=device
)


# --------------------------------------------------
# Generate
# --------------------------------------------------

generated = model.generate(
    input_tensor,
    max_new_tokens=500,
    temperature=0.8,
    top_k=20
)


# --------------------------------------------------
# Decode
# --------------------------------------------------

generated_text = tokenizer.decode(
    generated[0].tolist()
)


print("\n" + "=" * 60)

print(generated_text)

print("=" * 60)