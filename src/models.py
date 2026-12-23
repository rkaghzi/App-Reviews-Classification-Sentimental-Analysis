import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class JointMultiTaskTransformer(nn.Module):
    # Shared transformer encoder with dropout and two linear classification heads
    def __init__(self, model_name: str, num_types: int = 3, num_sents: int = 3, dropout: float = 0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.type_head = nn.Linear(hidden, num_types)
        self.sent_head = nn.Linear(hidden, num_sents)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Pool [CLS] token representation for both classification heads
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = self.dropout(outputs.last_hidden_state[:, 0, :])
        return self.type_head(cls_rep), self.sent_head(cls_rep)
