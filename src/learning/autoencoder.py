import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

class VAE(pl.LightningModule):
    def __init__(self, input_dim=2000, latent_dim=16, encoder_hidden_dims=[64, 32], learning_rate=1e-3):
        super(VAE, self).__init__()
        self.save_hyperparameters()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate

        # Encoder
        modules = []
        in_channels = 1
        current_dim = input_dim
        for h_dim in encoder_hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, h_dim, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU()
                )
            )
            in_channels = h_dim
            current_dim = self._conv_output_dim(current_dim, kernel_size=4, stride=2, padding=1)
        self.encoder = nn.Sequential(*modules)
        self.enc_output_dim = current_dim

        # Latent space
        self.fc_mu = nn.Linear(encoder_hidden_dims[-1] * self.enc_output_dim, latent_dim)
        self.fc_logvar = nn.Linear(encoder_hidden_dims[-1] * self.enc_output_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, encoder_hidden_dims[-1] * self.enc_output_dim)

        # Decoder
        modules = []
        decoder_hidden_dims = encoder_hidden_dims[::-1]
        in_channels = decoder_hidden_dims[0]
        for i in range(len(decoder_hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose1d(
                        in_channels,
                        decoder_hidden_dims[i + 1],
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        output_padding=0
                    ),
                    nn.BatchNorm1d(decoder_hidden_dims[i + 1]),
                    nn.ReLU()
                )
            )
            in_channels = decoder_hidden_dims[i + 1]
        modules.append(
            nn.ConvTranspose1d(
                in_channels,
                out_channels=1,
                kernel_size=4,
                stride=2,
                padding=1,
                output_padding=0
            )
        )
        self.decoder = nn.Sequential(*modules)

    def _conv_output_dim(self, dim_size, kernel_size, stride, padding, dilation=1):
        return int((dim_size + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)

    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        # Clamping std to prevent NaN
        std = torch.clamp(std, min=1e-8)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(z.size(0), -1, self.enc_output_dim)
        x_recon = self.decoder(h)
        return torch.sigmoid(x_recon)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def _calculate_loss(self, recon_x, x, mu, logvar):
        # Reconstruction loss
        recon_loss = F.mse_loss(recon_x, x, reduction='mean')

        # KL divergence loss
        kld_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss
        loss = recon_loss + kld_loss
        return loss, recon_loss, kld_loss

    def training_step(self, batch, batch_idx):
        x, _ = batch
        recon_x, mu, logvar = self(x)
        loss, recon_loss, kld_loss = self._calculate_loss(recon_x, x, mu, logvar)
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_recon_loss', recon_loss)
        self.log('train_kld_loss', kld_loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        recon_x, mu, logvar = self(x)
        loss, recon_loss, kld_loss = self._calculate_loss(recon_x, x, mu, logvar)
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_recon_loss', recon_loss)
        self.log('val_kld_loss', kld_loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


class VAE_nn(nn.Module):
    def __init__(self, input_dim, latent_dim, encoder_hidden_dims=[64, 32]):
        super(VAE_nn, self).__init__()

        # Encoder
        self.encoder_hidden_dims = encoder_hidden_dims
        modules = []
        in_channels = 1
        current_dim = input_dim
        for h_dim in encoder_hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, h_dim, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU()
                )
            )
            in_channels = h_dim
            current_dim = self._conv_output_dim(current_dim, kernel_size=4, stride=2, padding=1)
        self.encoder = nn.Sequential(*modules)
        self.enc_output_dim = current_dim

        # Latent space
        self.fc_mu = nn.Linear(encoder_hidden_dims[-1] * self.enc_output_dim, latent_dim)
        self.fc_logvar = nn.Linear(encoder_hidden_dims[-1] * self.enc_output_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, encoder_hidden_dims[-1] * self.enc_output_dim)

        # Decoder
        modules = []
        decoder_hidden_dims = encoder_hidden_dims[::-1]
        in_channels = decoder_hidden_dims[0]
        for i in range(len(decoder_hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose1d(in_channels, decoder_hidden_dims[i + 1], kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm1d(decoder_hidden_dims[i + 1]),
                    nn.ReLU()
                )
            )
            in_channels = decoder_hidden_dims[i + 1]
        modules.append(
            nn.ConvTranspose1d(in_channels, out_channels=1, kernel_size=4, stride=2, padding=1)
        )
        self.decoder = nn.Sequential(*modules)

    def _conv_output_dim(self, dim_size, kernel_size, stride, padding, dilation=1):
        return int((dim_size + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)

    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(z.size(0), self.encoder_hidden_dims[-1], self.enc_output_dim)
        x_recon = self.decoder(h)
        return torch.sigmoid(x_recon)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    # Loss function
    def vae_loss(self, recon_x, x, mu, logvar):
        MSE = F.mse_loss(recon_x, x, reduction='sum')
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return MSE + KLD
