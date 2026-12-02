import torch
import matplotlib.pyplot as plt

from autoencoder import Autoencoder
from image_dataset import load_image_datasets

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    _, _, test_dataset = load_image_datasets()

    model = Autoencoder(latent_dim=16).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/autoencoder_bce.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    images = torch.stack([
        test_dataset[i] for i in range(8)
    ]).to(DEVICE)

    with torch.no_grad():
        latent = model.encoder(images)
        logits = model.decoder(latent)
        reconstructed = torch.sigmoid(logits)
        print("Input max:", images.max().item())

        print("Prediction min:", reconstructed.min().item())
        print("Prediction max:", reconstructed.max().item())
        print("Prediction mean:", reconstructed.mean().item())

        print("Latent min:", latent.min().item())
        print("Latent max:", latent.max().item())
        print("Latent std:", latent.std().item())

    print("Images:", images.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstructed.shape)

    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()

    fig, axes = plt.subplots(
        2, 8, figsize=(16, 4)
    )

    for i in range(8):

        axes[0, i].imshow(
            images[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1, i].imshow(
            reconstructed[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    axes[0, 0].set_title("Original")
    axes[1, 0].set_title("Reconstructed")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()