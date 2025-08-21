# --------------------------------------------------------
# References:
# https://github.com/jxhe/unify-parameter-efficient-tuning
# --------------------------------------------------------

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    def __init__(self,
                 config=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="bert",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in",
                 moe_num = 8):
        super().__init__()
        self.n_embd = config.d_model if d_model is None else d_model
        self.down_size = config.attn_bn if bottleneck is None else bottleneck
        self.temperature_r = config.temperature_r

        # self.scale_nov = config.scale_nov
        self.moe_mark = config.moe_mark

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.moe_num = moe_num
        if self.moe_num > 0:
            self.rounte = nn.Linear(self.n_embd, self.moe_num, bias=False)
        else:
            self.rounte = None

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None, return_cls=False):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        if self.moe_num > 0:
            rounte = self.rounte(x) # [B, T, M]
            rounte = F.softmax(rounte / self.temperature_r, dim=-1)
            assign = rounte.mean(dim=1) # [B, M]
            rounte = rounte.repeat(1, 1, self.down_size // self.moe_num) # [B, T, D]
        else:
            assign = None
            rounte = None

        down = self.down_proj(x)
        down = self.non_linear_func(down)

        down = nn.functional.dropout(down, p=self.dropout, training=self.training)

        if self.moe_num > 0:
            down = down * rounte * self.moe_num

        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output, assign

