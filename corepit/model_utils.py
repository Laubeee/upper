import numpy as np
import torch

from transformers.modeling_outputs import BaseModelOutput
from transformers.models.data2vec.modeling_data2vec_audio import Data2VecAudioEncoder


def get_target_times(n_samples, input_size, hop_size, sampling_rate):
        # NOTE: this assumes sample 0 corresponds to the starting point
        half_input = input_size // 2
        #      np.arange(200,        n_samples - 200 + 1,        320     ) / sampling_rate
        return np.arange(half_input, n_samples - half_input + 1, hop_size) / sampling_rate


def argrelmax_custom(data: np.ndarray, min_threshold: float, order=1):
    # adapted from scipy argrelmax
    results = data > min_threshold
    locs = np.arange(0, data.shape[0])[results]
    main = data.take(locs, axis=0, mode='clip')
    for shift in range(1, order + 1):
        if ~results.any():
            return np.nonzero(results)[0]
        plus = data.take(locs + shift, axis=0, mode='clip')
        minus = data.take(locs - shift, axis=0, mode='clip')
        results[locs] &= (main >= plus) & (main >= minus)  # greater-than to include border values (and potential "flat" peak with 2 peak values next to each other)
    return np.nonzero(results)[0]


class NoOp(torch.nn.Module):
    def __init__(self, outputGenerator=None, *args: any, **kwargs: any) -> None:
        super().__init__()
        self.outputGenerator = outputGenerator

    def forward(self, input: torch.Tensor, *args: any, **kwargs: any) -> torch.Tensor:
        if self.outputGenerator:
            return self.outputGenerator(input, *args, **kwargs)
        else:
            return input


class Data2VecAudioConcatEncoder(torch.nn.Module):
    """ An alternative encoder to Data2VecAudioEncoder that simply concatenates the output from the feature extractor 
    with the positional convolutions """
    
    def __init__(self, encoder: Data2VecAudioEncoder):  #  encoder.pos_conv_embed, encoder.layer_norm.eps
        super().__init__()
        self.pos_conv_embed = encoder.pos_conv_embed
        self.output_dim = self.pos_conv_embed.layers[0].conv.in_channels + self.pos_conv_embed.layers[-1].conv.out_channels
        self.layer_norm = torch.nn.LayerNorm(self.output_dim, eps=encoder.layer_norm.eps)
        self.dropout = encoder.dropout

    def forward(self, x: torch.tensor, **kwargs):
        position_embeddings = self.pos_conv_embed(x)
        x = torch.cat((x, position_embeddings), dim=-1)
        x = self.layer_norm(x)
        x = self.dropout(x)
        return BaseModelOutput(last_hidden_state=x, hidden_states=None, attentions=None)


class Data2VecAudioConcatEncoderWithAttention(torch.nn.Module):
    """ An alternative encoder to Data2VecAudioEncoder that simply concatenates the output from the feature extractor 
    with the positional convolutions """
    
    def __init__(self, encoder: Data2VecAudioEncoder):  #  encoder.pos_conv_embed, encoder.layer_norm.eps
        super().__init__()
        self.encoder = encoder
        self.output_dim = encoder.pos_conv_embed.layers[0].conv.in_channels + encoder.layer_norm.normalized_shape[0]

    def forward(self, x: torch.tensor, **kwargs):
        hidden_states = self.encoder(x, **kwargs)
        x = torch.cat((x, hidden_states['last_hidden_state']), dim=-1)
        return BaseModelOutput(last_hidden_state=x, hidden_states=None, attentions=None)
