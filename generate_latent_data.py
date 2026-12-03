import numpy as np
import torch

from autoencoder import Autoencoder

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 16
BATCH_SIZE = 128

def load_autoencoder():
    model = Autoencoder(
                latent_dim=LATENT_DIM
                ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/autoencoder_bce.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    model.requires_grad_(False) # freeze the autoencoder

    return model

# create latent representations from the frozen autoencoder
def encode_observations(model, observations):
    num_trajectories, num_frames, H, W = (observations.shape)

    images = observations.reshape(-1, H, W)

    latents = []

    with torch.no_grad():
        for i in range(0, len(images), BATCH_SIZE):
            batch = images[i:i + BATCH_SIZE]
            batch = torch.from_numpy(batch)
            batch = batch.unsqueeze(1).to(DEVICE)

            z = model.encoder(batch)
            latents.append(z.cpu().numpy())

    latents = np.concatenate(latents, axis=0)
    latents = latents.reshape(
                    num_trajectories,
                    num_frames,
                    LATENT_DIM
                )

    return latents

if __name__ == "__main__":

    data = np.load("data/visual_dataset.npz")

    observations = data["observations"]
    states = data["states"]
    actions = data["actions"]

    model = load_autoencoder()

    latents = encode_observations(
        model, observations
    )

    np.savez(
        "data/latent_dataset.npz",
        latents=latents,
        states=states,
        actions=actions
    )

    print("Latents:", latents.shape)
    print("Actions:", actions.shape)
    print("States:", states.shape)


