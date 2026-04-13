import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", out_dim=256):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.model.config.hidden_size, out_dim)

    def forward(self, text_list):
        inputs = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(self.model.device)
        outputs = self.model(**inputs)
        # Use CLS token embedding
        cls_embeds = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_embeds)
