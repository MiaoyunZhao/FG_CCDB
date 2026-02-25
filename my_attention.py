import torch
from torch.nn import functional as F
from transformers import BertTokenizer, BertForSequenceClassification
from transformers.models.bert.modeling_bert import BertSelfAttention
import numpy as np

# 自定义 Self-Attention 层，保留原逻辑
class CustomBertSelfAttention(BertSelfAttention):
    def forward(
        self, hidden_states, attention_mask=None, head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
        past_key_value=None, output_attentions=False,
    ):
        # 强制开启输出 attention（调试/可视化用）
        output_attentions = True
        return super().forward(
            hidden_states, attention_mask, head_mask,
            encoder_hidden_states, encoder_attention_mask,
            past_key_value, output_attentions,
        )

# 自定义滑动窗口 Attention Mask（大小为 window_size）
def build_sliding_attention_mask(seq_len, window_size=10):
    mask = torch.zeros(seq_len, seq_len)
    for i in range(seq_len):
        for j in range(max(0, i - window_size), min(seq_len, i + window_size + 1)):
            mask[i, j] = 1
    # return mask.unsqueeze(0).unsqueeze(1)  # shape: [1, 1, seq_len, seq_len]
    return mask.unsqueeze(0)

'''
for i in range(len(model.bert.encoder.layer)):
    model.bert.encoder.layer[i].attention.self = CustomBertSelfAttention(model.config)

custom_mask = build_sliding_attention_mask(seq_len, window_size=2)
attention_mask = (1.0 - custom_mask) * -1e9

outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
'''