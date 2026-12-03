import math
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 16
POS_WEIGHT = 100.0


def load_checkpoint(model, path):
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.eval()


def decode(autoencoder, latents, corrected=False):
    logits = autoencoder.decoder(latents)
    if corrected:
        logits = logits - math.log(POS_WEIGHT)
    return torch.sigmoid(logits)
