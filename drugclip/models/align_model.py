import torch
import torch.nn as nn
import torch.nn.functional as F
from drugclip.models.graph_encoder import SchNetEncoder
from drugclip.models.text_encoder import TextEncoder


class DrugCLIP(nn.Module):
    def __init__(
        self, hidden_channels=128, out_dim=256, text_model="distilbert-base-uncased"
    ):
        super().__init__()
        self.graph_encoder = SchNetEncoder(
            hidden_channels=hidden_channels, out_dim=out_dim
        )
        self.text_encoder = TextEncoder(model_name=text_model, out_dim=out_dim)
        # Learnable temperature parameter like CLIP
        self.logit_scale = nn.Parameter(
            torch.ones([]) * 2.6592
        )  # Initialized to log(1/0.07)

    def forward(self, z, pos, batch, text_list):
        # Encode graph and text
        graph_embeds = self.graph_encoder(z, pos, batch)
        text_embeds = self.text_encoder(text_list)

        # Normalize embeddings
        graph_embeds = F.normalize(graph_embeds, p=2, dim=-1)
        text_embeds = F.normalize(text_embeds, p=2, dim=-1)

        # Calculate cosine similarity scaled by temperature
        logit_scale = self.logit_scale.exp()
        logits_per_graph = logit_scale * graph_embeds @ text_embeds.t()
        logits_per_text = logits_per_graph.t()

        return logits_per_graph, logits_per_text
