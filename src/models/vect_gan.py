"""
VECT-GAN: generative adversarial network that proposes novel feed formulations.

The Generator maps a latent vector to ingredient proportions (sum ~1,
each clipped to [0, max_proportion]).  The Discriminator scores the quality
of a formulation.  A reward term based on digestible-protein content and
the digital-twin prediction guides the generator towards better candidates.
"""

import os
import re
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.digital_twin import fishmet_growth_predictor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------


class Generator(nn.Module):
    """Maps latent ``z`` → ingredient proportions."""

    def __init__(self, latent_dim: int, n_ingredients: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, n_ingredients),
        )

    def forward(
        self, z: torch.Tensor, temperature: float = 1.0
    ) -> torch.Tensor:
        props = torch.softmax(self.net(z) / temperature, dim=-1)
        props = torch.clamp(props, 0.0, 0.4)
        props = props / (props.sum(dim=-1, keepdim=True) + 1e-8)
        return props


class Discriminator(nn.Module):
    """Scores ingredient-proportion vectors."""

    def __init__(self, n_ingredients: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_ingredients, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Reward helper
# ---------------------------------------------------------------------------


def _compute_reward(proportions: np.ndarray, dp_per_ingredient: np.ndarray) -> float:
    """Reward = (1 / FCR) * digestible-protein score of formulation."""
    dp_score = float(np.dot(proportions, dp_per_ingredient))
    twin_out = fishmet_growth_predictor(
        {str(i): float(p) for i, p in enumerate(proportions)}
    )
    fcr = twin_out.get("FCR", 1.05)
    if fcr <= 0:
        fcr = 1.05
    return (1.0 / fcr) * dp_score


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_vect_gan(
    features_path: str,
    epochs: int,
    config: dict,
    device: Optional[torch.device] = None,
) -> Generator:
    """Train VECT-GAN to generate candidate formulations.

    Parameters
    ----------
    features_path : str
        Path to ``features.csv``.
    epochs : int
        Number of training epochs.
    config : dict
        Full project config.
    device : torch.device, optional

    Returns
    -------
    Generator
        Trained generator.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vg = config.get("vect_gan", {})
    latent_dim = vg.get("latent_dim", 64)
    temperature = vg.get("temperature", 1.0)
    reward_weight = vg.get("reward_weight", 0.1)
    batch_size = vg.get("batch_size", 32)
    lr = vg.get("learning_rate", 0.0002)
    checkpoint_dir = vg.get("checkpoint_dir", "models")
    steps_per_epoch = max(1, int(vg.get("steps_per_epoch", 50)))

    # ---- load features (1 row per ingredient) ----
    feat_df = pd.read_csv(features_path)
    n_ingredients = len(feat_df)
    if n_ingredients == 0:
        raise ValueError("features.csv is empty")

    logger.info("VECT-GAN: %d ingredients in dataset", n_ingredients)

    # Digestible-protein per ingredient row
    dp_col = next(
        (c for c in feat_df.columns if "digestible_protein" in c.lower()),
        None,
    )
    if dp_col is not None:
        dp_arr = feat_df[dp_col].fillna(0).values.astype(np.float32)
    else:
        logger.warning("digestible_protein column not found — reward will be 0")
        dp_arr = np.zeros(n_ingredients, dtype=np.float32)

    # ---- build models ----
    G = Generator(latent_dim, n_ingredients).to(device)
    D = Discriminator(n_ingredients).to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs(checkpoint_dir, exist_ok=True)

    # ---- training ----
    n_batches = max(1, batch_size)
    for epoch in range(1, epochs + 1):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        epoch_reward = 0.0

        # Multiple gradient steps per epoch — a single step per epoch barely
        # moves the weights from initialisation (50 epochs == 50 steps).
        for _step in range(steps_per_epoch):
            # -- train D --
            z = torch.randn(n_batches, latent_dim, device=device)
            fake = G(z, temperature=temperature).detach()
            # "Real" formulations: uniform Dirichlet(alpha=1) samples
            real = torch.from_numpy(
                np.random.dirichlet(np.ones(n_ingredients), size=n_batches)
            ).float().to(device)

            d_real = D(real)
            d_fake = D(fake)
            loss_D = criterion(d_real, torch.ones_like(d_real)) + criterion(
                d_fake, torch.zeros_like(d_fake)
            )
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # -- train G --
            z = torch.randn(n_batches, latent_dim, device=device)
            fake = G(z, temperature=temperature)
            d_fake = D(fake)
            loss_G_bce = criterion(d_fake, torch.ones_like(d_fake))

            fake_np = fake.detach().cpu().numpy()
            rewards = [_compute_reward(r, dp_arr) for r in fake_np]
            mean_reward = float(np.mean(rewards)) if rewards else 0.0

            loss_G = loss_G_bce - reward_weight * mean_reward

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()
            epoch_reward += mean_reward

        epoch_g_loss /= steps_per_epoch
        epoch_d_loss /= steps_per_epoch
        epoch_reward /= steps_per_epoch

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Epoch %3d/%d  G_loss=%.4f  D_loss=%.4f  mean_reward=%.4f",
                epoch,
                epochs,
                epoch_g_loss,
                epoch_d_loss,
                epoch_reward,
            )

        if epoch % 10 == 0 or epoch == epochs:
            ckpt = {
                "epoch": epoch,
                "G_state_dict": G.state_dict(),
                "D_state_dict": D.state_dict(),
                "opt_G": opt_G.state_dict(),
                "opt_D": opt_D.state_dict(),
                "n_ingredients": n_ingredients,
                "ingredient_names": feat_df.get("ingredient_name", pd.Index(range(n_ingredients))).tolist(),
            }
            ckpt_path = os.path.join(checkpoint_dir, f"vect_gan_epoch_{epoch}.pt")
            torch.save(ckpt, ckpt_path)
            logger.info("Checkpoint saved: %s", ckpt_path)

    return G


# ---------------------------------------------------------------------------
# Candidate generation from saved checkpoint
# ---------------------------------------------------------------------------


def _find_latest_checkpoint(checkpoint_dir: str) -> str:
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {checkpoint_dir}")
    files = [f for f in os.listdir(checkpoint_dir) if f.startswith("vect_gan_epoch_")]
    if not files:
        raise FileNotFoundError("No VECT-GAN checkpoints found")
    files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]), reverse=True)
    return os.path.join(checkpoint_dir, files[0])


def generate_candidates(
    n: int = 50,
    config: Optional[dict] = None,
    checkpoint_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate *n* candidate formulations from a trained generator.

    Returns a DataFrame where each row is a formulation with columns
    ``ingredient_0 … ingredient_{k-1}`` plus evaluation columns
    (SGR, FCR, Intake, digestible_protein).
    """
    if config is None:
        raise ValueError("config dict is required")

    vg = config.get("vect_gan", {})
    latent_dim = vg.get("latent_dim", 64)
    temperature = vg.get("temperature", 1.0)
    checkpoint_dir = vg.get("checkpoint_dir", "models")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is None:
        checkpoint_path = _find_latest_checkpoint(checkpoint_dir)

    logger.info("Loading checkpoint: %s", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device)
    n_ingredients = ckpt.get("n_ingredients", 0)
    ingr_names: List[str] = ckpt.get("ingredient_names", [])
    if n_ingredients == 0:
        raise ValueError("Checkpoint metadata missing n_ingredients")

    if not ingr_names:
        ingr_names = [f"ingredient_{i}" for i in range(n_ingredients)]

    G = Generator(latent_dim, n_ingredients).to(device)
    G.load_state_dict(ckpt["G_state_dict"])
    G.eval()

    with torch.no_grad():
        z = torch.randn(n, latent_dim, device=device)
        props = G(z, temperature=temperature).cpu().numpy()

    # Build DF with ingredient names as columns
    df = pd.DataFrame(props, columns=ingr_names)

    # Evaluate
    dp_col = None
    cost_col = None
    features_path = os.path.join(
        config.get("data", {}).get("processed_dir", "data/processed"),
        "features.csv",
    )
    if os.path.exists(features_path):
        feat = pd.read_csv(features_path)
        dp_col_name = next(
            (c for c in feat.columns if "digestible_protein" in c.lower()),
            None,
        )
        if dp_col_name is not None:
            dp_col = feat[dp_col_name].fillna(0).values.astype(np.float32)
        # Cost per ingredient — same lookup order as the MOGA optimiser, so
        # GAN candidates carry a ``cost`` comparable with the Pareto front.
        cost_col_name = next(
            (c for c in feat.columns if "cost_per_kg_usd_eur" in c.lower()),
            None,
        )
        if cost_col_name is None:
            cost_col_name = next(
                (c for c in feat.columns if "cost_per_kg" in c.lower()), None
            )
        if cost_col_name is not None:
            cost_col = feat[cost_col_name].fillna(0).values.astype(np.float32)

    sgr, fcr, intake, dp_score, cost_vals = [], [], [], [], []
    for _, row in df.iterrows():
        ingr_vec = {str(i): row[c] for i, c in enumerate(ingr_names)}
        twin = fishmet_growth_predictor(ingr_vec)
        sgr.append(twin.get("SGR", 0))
        fcr.append(twin.get("FCR", 0))
        intake.append(twin.get("Intake", 0))

        if dp_col is not None:
            dp_score.append(float(np.dot(row.values[:n_ingredients], dp_col)))
        else:
            dp_score.append(0.0)

        if cost_col is not None:
            cost_vals.append(float(np.dot(row.values[:n_ingredients], cost_col)))
        else:
            cost_vals.append(0.0)

    df["cost"] = cost_vals
    df["SGR"] = sgr
    df["FCR"] = fcr
    df["Intake"] = intake
    df["digestible_protein"] = dp_score

    logger.info("Generated %d candidate formulations", n)
    return df
