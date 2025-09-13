import os
import numpy as np
import torch
from torch.optim.optimizer import Optimizer
from torch.nn.utils import prune
from transformers import Wav2Vec2Processor, Data2VecAudioModel, Wav2Vec2FeatureExtractor, AutoModel
from transformers.models.data2vec.modeling_data2vec_audio import Data2VecAudioFeatureEncoder, Data2VecAudioFeatureProjection, Data2VecAudioEncoder, Data2VecAudioConfig
from transformers.modeling_outputs import BaseModelOutput

from resampy import resample  # import torchaudio.transforms as T

from .model_utils import get_target_times, NoOp, Data2VecAudioConcatEncoder, Data2VecAudioConcatEncoderWithAttention, argrelmax_custom


class PitchModel(torch.nn.Module):
    def __init__(self, label_range, n_outputs_per_semitone, device, prediction_local_avg_neighborhood, input_size, hop_size) -> None:
        super().__init__()
        self.label_range = label_range
        self.n_outputs_per_semitone = n_outputs_per_semitone
        self.output_dim = (label_range[1] - label_range[0] + 1) * n_outputs_per_semitone
        self.device = device
        self.prediction_local_avg_neighborhood = prediction_local_avg_neighborhood  # number of neighbors to include in local average on both sides
        self.output_midi_values = self.output_to_midi(np.arange(self.output_dim))  # midi values corresponding to each output class
        self.input_size = input_size
        self.hop_size = hop_size
        self.sampling_rate = 0  # inheriting models need to set this properly!

    def output_to_midi(self, out_idx):
        return ((out_idx - self.n_outputs_per_semitone // 2) / self.n_outputs_per_semitone) + self.label_range[0]
    
    def to_local_average_midi(self, activation):
        """
        find the weighted average cents near the argmax bin
        inspired by https://github.com/marl/crepe/blob/c49e92e6f468716c9e3651c737d8920faa8c0498/crepe/core.py#L95C1-L119C63
        note: this seems to be slower with torch (perhaps not parallel enough?)

        activations: raw activations ([Batch,Time], OutputClasses)
        """
        dim1 = None
        if activation.ndim > 2:
            dim1 = activation.shape[0]
            activation = activation.reshape((-1, activation.shape[-1]))  # make 2D [batch,classes]
        center_indices = activation.argmax(axis=-1)
        lavg = self._local_average(activation, center_indices)
        if dim1:
            return lavg.reshape((dim1, -1))
        else:
            return lavg
        
    def to_local_average_midi_multipitch(self, activation, peak_threshold=0.1) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        find peaks and calculate the weighted average cents within `prediction_local_avg_neighborhood` outputs

        activations: raw activations ([Batch,Time], OutputClasses)
        returns: list of list of pitches and list of list of corresponding confidences
        """

        pitches_list = []
        confidences_list = []
        for act in activation.reshape((-1, activation.shape[-1])):
            pitches = np.array([])
            confidences = np.array([])
            peak_indices = argrelmax_custom(act, peak_threshold, order=2)
            lavgs = self._local_average(act, peak_indices)
            mask = lavgs > 0
            pitches = np.concatenate((pitches, lavgs[mask]))
            confidences = np.concatenate((confidences, act[peak_indices[mask]]))
            pitches_list.append(pitches)
            confidences_list.append(confidences)
        return pitches_list, confidences_list
    
    def get_target_times(self, n_samples):
        """ convenience method """
        return get_target_times(n_samples, self.input_size, self.hop_size, self.sampling_rate)
    
    def _local_average(self, activation, center_indices):
        """
        activations: raw activations ([n], OutputClasses)
        center_indices: scalar or array of scalars
        """
        starts = np.maximum(0, center_indices - self.prediction_local_avg_neighborhood)  # fmax
        ends = np.minimum(activation.shape[-1], center_indices + self.prediction_local_avg_neighborhood + 1)  # fmin
        
        r = np.arange(activation.shape[-1])  # Range array for the length of outputs
        mask = (r >= np.expand_dims(starts, -1)) & (r < np.expand_dims(ends, -1))  # Broadcasting magic to give us the mask of places
        masked_activations = activation * mask
        numerator = np.sum(masked_activations * self.output_midi_values, axis=-1)
        denominator = np.sum(masked_activations, axis=-1)
        return np.where(denominator != 0, numerator / denominator, 0)
    
    def get_model_state(self):
        raise NotImplementedError()


class MERT_Base(PitchModel):
    INPUT_SIZE = 400
    HOP_SIZE = 320

    def __init__(self, processor, model, label_range=(21, 108), n_outputs_per_semitone=5, n_hidden_units=[512], device="cpu", 
                 n_layers=(-1, 0), prediction_local_avg_neighborhood=4, train_encoder=False, train_FE=False, concat_feature_extractor=False):
        super().__init__(label_range, n_outputs_per_semitone, device, prediction_local_avg_neighborhood, self.INPUT_SIZE, self.HOP_SIZE)
        self.processor = processor
        self.model = model
        self.n_hidden_units = n_hidden_units
        self.n_pos_conv_embed_layers = len(self.model.encoder.pos_conv_embed.layers) if n_layers[0] < 0 else n_layers[0]
        self.n_attention_layers = len(self.model.encoder.layers) if n_layers[1] < 0 else n_layers[1]
        self.train_encoder = train_encoder
        self.train_FE = train_FE
        self.concat_feature_extractor = concat_feature_extractor

        # crop model
        if self.n_pos_conv_embed_layers == 0 and self.n_attention_layers == 0:
            self.model.encoder = NoOp(lambda input, **kwargs: BaseModelOutput(last_hidden_state=input, hidden_states=None, attentions=None))
            input_dim = self.model.feature_projection.projection.out_features
        else:
            if self.n_pos_conv_embed_layers < len(self.model.encoder.pos_conv_embed.layers):
                if self.train_encoder:
                    self.model.encoder.layer_norm.reset_parameters()  # reset layer norm for re-training
                else:
                    self.model.encoder.layer_norm = torch.nn.Identity()  # replace trained layer norm with NoOp
            
            self.model.encoder.pos_conv_embed.layers = self.model.encoder.pos_conv_embed.layers[0:self.n_pos_conv_embed_layers]
            self.model.encoder.layers = self.model.encoder.layers[0:self.n_attention_layers]

            if self.concat_feature_extractor:
                self.model.encoder = Data2VecAudioConcatEncoder(self.model.encoder) if self.n_attention_layers == 0 else \
                    Data2VecAudioConcatEncoderWithAttention(self.model.encoder)
                input_dim = self.model.encoder.output_dim
            else:
                input_dim = self.model.encoder.layer_norm.normalized_shape[0]
        
        self.model.to(device)

        for p in self.model.parameters():  # freeze model
            p.requires_grad = False
        if self.train_FE:
            for p in self.model.parameters():  # un-freeze all layers
                p.requires_grad = True
        elif self.train_encoder:
            for p in self.model.encoder.parameters():  # un-freeze encoder
                p.requires_grad = True
        
        self.downstream = _create_dense_net(input_dim, self.output_dim, n_hidden_units).to(device)

        self.hide_notifications_dict = {}
        
    def train(self, mode: bool = True):
        self.downstream.train(mode)
        if self.train_encoder:
            if self.train_FE:
                self.model.feature_extractor.train(mode)
                self.model.feature_projection.train(mode)
            self.model.encoder.train(mode)
    
    def eval(self):
        self.train(False)
    
    def get_init_args(self):
        if not hasattr(self, "n_hidden_units"):
            self.n_hidden_units = [l.out_features for l in self.downstream[:-1] if type(l) == torch.nn.Linear] 
        if not hasattr(self, "n_pos_conv_embed_layers"):
            self.n_pos_conv_embed_layers = len(self.model.encoder.pos_conv_embed.layers)
        if not hasattr(self, "n_attention_layers"):
            self.n_attention_layers = len(self.model.encoder.layers)
        attrs = ["label_range", "n_outputs_per_semitone", "n_hidden_units", "device", "n_pos_conv_embed_layers", "n_attention_layers", 
                 "prediction_local_avg_neighborhood", "train_encoder", "train_FE", "concat_feature_extractor"]
        return {attr:getattr(self, attr) for attr in attrs}
    
    def preproc_inputs(self, audio, sr, center=False):
        return _preproc_inputs(self.processor, audio, sr, self.sampling_rate, self.input_size, center, self.hide_notifications_dict).to(self.device)

    def forward(self, audio, sr, center=False):
        inputs = self.preproc_inputs(audio, sr, center)
        with torch.set_grad_enabled(self.train_encoder):  # False will cause NO gradients to be computed, also during forward-pass.
            outputs = self.model(**inputs, output_hidden_states=False)  # last_hidden_state, extract_features, hidden_states
        return self.downstream(outputs['last_hidden_state'])

    def predict(self, audio, sr, center=False):
        """ forward without gradient computation
        returns local average pitch estimations (in midi) and confidences
        """
        with torch.no_grad():
            outputs = self.forward(audio, sr, center)
            # predictions = self.output_to_midi(outputs.mean(axis=-2).argmax(axis=-1)).numpy(force=True)
            return torch.sigmoid(outputs).numpy(force=True)
    
    def get_model_state(self):
        model_state = {}
        if self.train_FE:
            model_state['backbone_state'] = self.model.state_dict()
        elif self.train_encoder:
            model_state['backbone_encoder_state'] = self.model.encoder.state_dict()
        return model_state | {
            'model_type': type(self),  # such that we can instantiate it?
            'init_args': self.get_init_args(),  # arguments to be passed to constructor
            'downstream_state': self.downstream.state_dict(),
        }
    
    def load_state(self, d):
        pruning_layers = []
        downstream_pruning_names = ["linear_1", "linear_2", "linear_3"]
        for n in downstream_pruning_names:
            if f"{n}.weight_orig" in d['downstream_state'] and f"{n}.weight_mask" in d['downstream_state']:
                layer = getattr(self.downstream, n)
                prune.identity(layer, 'weight')
                pruning_layers.append(layer)

        self.downstream.load_state_dict(d['downstream_state'])
        if 'backbone_state' in d:
            bs = d['backbone_state']
            for i in range(len(self.model.feature_extractor.conv_layers)):
                if f"feature_extractor.conv_layers.{i}.conv.weight_orig" in bs and f"feature_extractor.conv_layers.{i}.conv.weight_mask" in bs:
                    prune.identity(self.model.feature_extractor.conv_layers[i].conv, 'weight')
                    pruning_layers.append(self.model.feature_extractor.conv_layers[i].conv)
            if "feature_projection.projection.weight_orig" in bs and "feature_projection.projection.weight_mask" in bs:
                prune.identity(self.model.feature_projection.projection, 'weight')
                pruning_layers.append(self.model.feature_projection.projection)
            for i in range(len(self.model.encoder.pos_conv_embed.layers)):
                if f"encoder.pos_conv_embed.layers.{i}.conv.weight_orig" in bs and f"encoder.pos_conv_embed.layers.{i}.conv.weight_mask" in bs:
                    prune.identity(self.model.encoder.pos_conv_embed.layers[i].conv, 'weight')
                    pruning_layers.append(self.model.encoder.pos_conv_embed.layers[i].conv)
            self.model.load_state_dict(bs)
        elif 'backbone_encoder_state' in d:
            bes = d['backbone_encoder_state']
            for i in range(len(self.model.encoder.pos_conv_embed.layers)):
                if f"pos_conv_embed.layers.{i}.conv.weight_orig" in bes and f"pos_conv_embed.layers.{i}.conv.weight_mask" in bes:
                    prune.identity(self.model.encoder.pos_conv_embed.layers[i].conv, 'weight')
                    pruning_layers.append(self.model.encoder.pos_conv_embed.layers[i].conv)
            self.model.encoder.load_state_dict(bes)
        
        for layer in pruning_layers:
            prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization), if present
    
    def restore_optimizer(self, optimizer_state):
        opt = torch.optim.Adam(self.downstream.parameters())
        if self.train_encoder:
            opt.add_param_group({'params': self.model.encoder.parameters()})
        if self.train_FE:
            opt.add_param_group({'params': list(self.model.feature_extractor.parameters()) + list(self.model.feature_projection.parameters())})
        opt.load_state_dict(optimizer_state)  # state includes lr
        return opt


class Data2VecFineTuning(MERT_Base):
    def __init__(self, label_range=(21, 108), n_outputs_per_semitone=5, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 prediction_local_avg_neighborhood=4, train_encoder=False, train_FE=False, concat_feature_extractor=False):
        processor = Wav2Vec2Processor.from_pretrained("facebook/data2vec-audio-base-960h")
        model = Data2VecAudioModel.from_pretrained("m-a-p/music2vec-v1")
        super().__init__(processor, model, label_range, n_outputs_per_semitone, n_hidden_units, device, 
                         n_layers, prediction_local_avg_neighborhood, train_encoder, train_FE, concat_feature_extractor)
        self.sampling_rate = processor.feature_extractor.sampling_rate


class MERTv0pFineTuning(MERT_Base):
    def __init__(self, label_range=(21, 108), n_outputs_per_semitone=5, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 prediction_local_avg_neighborhood=4, train_encoder=False, train_FE=False, concat_feature_extractor=False):
        processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v0-public", trust_remote_code=True)
        model = AutoModel.from_pretrained("m-a-p/MERT-v0-public", trust_remote_code=True)
        super().__init__(processor, model, label_range, n_outputs_per_semitone, n_hidden_units, device, 
                         n_layers, prediction_local_avg_neighborhood, train_encoder, train_FE, concat_feature_extractor)
        self.sampling_rate = processor.sampling_rate


class ModelTrainer():
    model: PitchModel
    optimizer: Optimizer
    logs: dict

    """ wrapper object to store optimizer and metric history """
    def __init__(self, model: PitchModel, optimizer: Optimizer, logs: dict = {}):
        self.model = model
        self.optimizer = optimizer
        self.logs = logs  # dict where key = metric and value = list of values per epoch
    
    def save_state(self, filename):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        if not filename.endswith(".tar"):
            filename += ".tar"
        trainer_state = { 'optimizer_state': self.optimizer.state_dict(), 'logs': self.logs }
        torch.save(trainer_state | self.model.get_model_state(), filename)

    @staticmethod
    def load(filename, cpu=False):
        if filename.endswith(".tar"):
            return ModelTrainer.load_state(filename, cpu=cpu)
        return torch.load(filename, map_location=torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda'))
    
    @staticmethod
    def load_state(filename, cpu=False):
        d, device = ModelTrainer._load_state_dict(filename, cpu)
        model = ModelTrainer._load_model_from_state_dict(d, device)
        opt = model.restore_optimizer(d['optimizer_state'])
        return ModelTrainer(model, opt, d['logs'])
    
    @staticmethod
    def load_model(filename, cpu=False) -> PitchModel:
        d, device = ModelTrainer._load_state_dict(filename, cpu)
        return ModelTrainer._load_model_from_state_dict(d, device)
    
    @staticmethod
    def _load_state_dict(filename, cpu=False):
        device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
        print(f"loaded state to device {device}")
        d = torch.load(filename, map_location=device, weights_only=False)
        return d, device

    @staticmethod
    def _load_model_from_state_dict(d, device) -> PitchModel:
        # handle disentangled layer arguments
        if "n_attention_layers" in d['init_args']:
            if "n_pos_conv_embed_layers" in d['init_args']:
                d['init_args']['n_layers'] = (d['init_args']['n_pos_conv_embed_layers'], d['init_args']['n_attention_layers'])
                del d['init_args']['n_pos_conv_embed_layers']
            else:
                d['init_args']['n_layers'] = (-1, d['init_args']['n_attention_layers'])
            del d['init_args']['n_attention_layers']
        # handle older save states
        if "encoder_state" in d and d['encoder_state'] is not None:
            d['backbone_encoder_state'] = d['encoder_state']
            del d['encoder_state']
        
        # initialize instance of type model_type and load state
        if d['model_type'] not in [Data2VecFineTuning, MERTv0pFineTuning, SimplifiedD2vModel, CustomData2Vec]:
            raise ValueError(f"Model Type {d['model_type']} is not supported")
        model = d['model_type'](**(d['init_args'] | {"device": device}))
        model.load_state(d)
        # Remember to call model.eval() / model.train() to set dropout and batch normalization layers' mode before running inference. Failing to do this will yield inconsistent inference results
        return model
    
    def log(self, metric: str, epoch: int, value: float):
        if metric not in self.logs:
            self.logs[metric] = [None]*(epoch + 1)
            self.logs[metric][epoch] = value
        else:
            self.logs[metric] += [None]*(epoch + 1 - len(self.logs[metric]))
            self.logs[metric][epoch] = value


class SimplifiedD2vModel(Data2VecFineTuning):
    def __init__(self, label_range=(21, 108), n_outputs_per_semitone=5, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 prediction_local_avg_neighborhood=4, train_encoder=False, train_FE=False, concat_feature_extractor=False):
        super().__init__(label_range, n_outputs_per_semitone, n_hidden_units, device, n_layers, 
                 prediction_local_avg_neighborhood, train_encoder, train_FE, concat_feature_extractor)
        
        assert self.n_attention_layers == 0, "Attention is currently not supported for SimplifiedD2vModel"
        self.model = PlainD2vModel(self.model.feature_extractor, self.model.feature_projection, self.model.encoder, self.downstream)
        del self.downstream
    
    @classmethod
    def convertD2v(cls, d2v: Data2VecFineTuning):
        assert d2v.n_attention_layers == 0, "Attention is currently not supported for SimplifiedD2vModel"
        if isinstance(d2v, Data2VecFineTuning):
            d2v.model = PlainD2vModel(d2v.model.feature_extractor, d2v.model.feature_projection, d2v.model.encoder, d2v.downstream)
            del d2v.downstream
            d2v.__class__ = cls
        elif not isinstance(d2v, SimplifiedD2vModel):  # do nothing if is already a SimplifiedD2vModel
            raise ValueError(f"unexpected class type to convert to SimplifiedD2vModel: {type(d2v)}")
        
    def train(self, mode: bool = True):
        self.model.downstream.train(mode)
        if self.train_encoder or not mode:
            if self.train_FE or not mode:
                self.model.feature_extractor.train(mode)
                self.model.feature_projection.train(mode)
            self.model.encoder.train(mode)

    def eval(self):
        self.train(False)
        
    def forward(self, audio, sr, center=False):
        inputs = self.preproc_inputs(audio, sr, center)
        return self.model(inputs["input_values"])


class PlainD2vModel(torch.nn.Module):
    """ A Data2Vec model without attention and without all the framework functionality we don't use here """
    def __init__(self, feature_extractor: torch.nn.Module, feature_projection: torch.nn.Module, encoder: torch.nn.Module, downstream: torch.nn.Sequential):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.feature_projection = feature_projection
        self.encoder = encoder
        self.downstream = downstream
    
    def forward(self, input_values: torch.FloatTensor):
        with torch.set_grad_enabled(self.feature_extractor.training):
            extract_features = self.feature_extractor(input_values)
            extract_features = extract_features.transpose(1, 2)
            hidden_states, norm_extract_features = self.feature_projection(extract_features)

        # encoder w/o attention
        with torch.set_grad_enabled(self.encoder.training):
            position_embeddings = self.encoder.pos_conv_embed(hidden_states)
            hidden_states = hidden_states + position_embeddings
            hidden_states = self.encoder.layer_norm(hidden_states)
            hidden_states = self.encoder.dropout(hidden_states)

        return self.downstream(hidden_states)

        # TODO: note that Data2VecAudioModel.freeze_feature_encoder() exists  (freezes feature extactor)

class CustomData2Vec(PitchModel):
    def __init__(self, label_range=(21, 108), n_outputs_per_semitone=5, conv_channels=512, hidden_channels=768, n_layers=5, 
                 kernel_size=19, conv_groups=16, n_hidden_units=[512], device="cpu",prediction_local_avg_neighborhood=4):
        super().__init__(label_range, n_outputs_per_semitone, device, prediction_local_avg_neighborhood, 400, 320)
        self.processor = Wav2Vec2Processor.from_pretrained("facebook/data2vec-audio-base-960h")

        config = Data2VecAudioConfig(
            num_feat_extract_layers=7, 
            conv_dim=[conv_channels]*7, 
            conv_kernel=[10, 3, 3, 3, 3, 2, 2],
            conv_stride=[5, 2, 2, 2, 2, 2, 2],
            conv_bias=False,
            feat_extract_activation="gelu",

            layer_norm_eps=1e-05,
            hidden_size=hidden_channels,
            feat_proj_dropout=0.0,

            num_conv_pos_embeddings=n_layers,
            conv_pos_kernel_size=kernel_size,
            num_conv_pos_embedding_groups=conv_groups,  # like n conv layers each seeing 1/nth of the channels
            hidden_dropout=0.1,
            hidden_act="gelu",

            num_hidden_layers=0,

            # "_attn_implementation_autoset": true,
            # "_name_or_path": "m-a-p/music2vec-v1",
            # "architectures": ["Data2VecAudioModel"],
            # "model_type": "data2vec-audio",
            # "output_hidden_size": 768,
            # "torch_dtype": "float32",
            # "transformers_version": "4.46.1",
            # "vocab_size": "/home/acp21aao/my_fastdata/MusicAudioPretrain_project_dir/MusicAudioPretrain//src/convert_HF/data2vec_base/config.json",
        )

        feature_extractor = Data2VecAudioFeatureEncoder(config)
        feature_projection = Data2VecAudioFeatureProjection(config)
        encoder = Data2VecAudioEncoder(config)  # use n_layers
        downstream = _create_dense_net(config.hidden_size, self.output_dim, n_hidden_units)
        self.model = PlainD2vModel(feature_extractor, feature_projection, encoder, downstream).to(device)
        
        self.n_hidden_units = n_hidden_units
        self.n_layers = n_layers
        self.sampling_rate = self.processor.feature_extractor.sampling_rate
        self.conv_channels = conv_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.conv_groups = conv_groups

        self.hide_notifications_dict = {}
        
    def train(self, mode: bool = True):
        self.model.downstream.train(mode)
        self.model.feature_extractor.train(mode)
        self.model.feature_projection.train(mode)
        self.model.encoder.train(mode)

    def eval(self):
        self.train(False)
        
    def forward(self, audio, sr, center=False):
        inputs = self.preproc_inputs(audio, sr, center)
        return self.model(inputs["input_values"])
    
    def get_init_args(self):
        attrs = ["label_range", "n_outputs_per_semitone", "n_hidden_units", "device", "prediction_local_avg_neighborhood", 
                 "n_layers", "conv_channels", "hidden_channels", "kernel_size", "conv_groups"]
        return {attr:getattr(self, attr) for attr in attrs}
    
    def preproc_inputs(self, audio, sr, center=False):
        return _preproc_inputs(self.processor, audio, sr, self.sampling_rate, self.input_size, center, self.hide_notifications_dict).to(self.device)

    def predict(self, audio, sr, center=False):
        """ forward without gradient computation
        returns local average pitch estimations (in midi) and confidences
        """
        with torch.no_grad():
            outputs = self.forward(audio, sr, center)
            # predictions = self.output_to_midi(outputs.mean(axis=-2).argmax(axis=-1)).numpy(force=True)
            return torch.sigmoid(outputs).numpy(force=True)

    def get_model_state(self):
        return {
            'model_type': type(self),  # such that we can instantiate it?
            'init_args': self.get_init_args(),  # arguments to be passed to constructor
            'model_state': self.model.state_dict(),
        }
    
    def load_state(self, d):
        # check for pruned layers and prepare them for loading
        pruning_layers = []
        s = d['model_state']
        for i in range(len(self.model.feature_extractor.conv_layers)):
            if f"feature_extractor.conv_layers.{i}.conv.weight_orig" in s and f"feature_extractor.conv_layers.{i}.conv.weight_mask" in s:
                prune.identity(self.model.feature_extractor.conv_layers[i].conv, 'weight')
                pruning_layers.append(self.model.feature_extractor.conv_layers[i].conv) 
        if "feature_projection.projection.weight_orig" in s and "feature_projection.projection.weight_mask" in s:
            prune.identity(self.model.feature_projection.projection, 'weight')
            pruning_layers.append(self.model.feature_projection.projection)
        for i in range(len(self.model.encoder.pos_conv_embed.layers)):
            if f"encoder.pos_conv_embed.layers.{i}.conv.weight_orig" in s and f"encoder.pos_conv_embed.layers.{i}.conv.weight_mask" in s:
                prune.identity(self.model.encoder.pos_conv_embed.layers[i].conv, 'weight')
                pruning_layers.append(self.model.encoder.pos_conv_embed.layers[i].conv)
        for i in range(len(self.n_hidden_units)):
            if f"downstream.linear_{i}.weight_orig" in s and f"downstream.linear_{i}.weight_mask" in s:
                layer = getattr(self.model.downstream, f"linear_{i}")
                prune.identity(layer, 'weight')
                pruning_layers.append(layer)

        self.model.load_state_dict(s)  # load state - including pruning masks, if present

        for layer in pruning_layers:
            prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization), if present
    
    def restore_optimizer(self, optimizer_state):
        opt = torch.optim.Adam(self.parameters())
        opt.load_state_dict(optimizer_state)  # state includes lr
        return opt


### Helper Functions ###

def _preproc_inputs(processor, audio, sr, target_sr, input_size, center=False, hide_notifications_dict=None):
    # input format [B, S, [C]] = batch, sample, [channel]
    # preproc resample and make mono if needed
    if len(audio.shape) >= 2 and audio.shape[-1] <= 2:  # if the last dimension has size 1 or 2, we assume it to be channels
        audio = audio.mean(-1)  # convert stereo to mono
        if 2 not in hide_notifications_dict:
            print("mono: ", audio.shape, audio.dtype, audio.min(), audio.max())
            hide_notifications_dict[2] = True

    if sr != target_sr:
        audio = resample(audio, sr, target_sr)  # default axis = -1
        if sr not in hide_notifications_dict:
            print(f"NOTE: resampling from {sr} to {target_sr}")
            hide_notifications_dict[sr] = True
    
    if center:
        audio = np.pad(audio, input_size // 2)

    inputs = processor(audio.astype(np.float64), sampling_rate=target_sr, return_tensors="pt")
    return inputs

def _create_dense_net(input_dim, output_dim, n_hidden_units):
    downstream = torch.nn.Sequential()
    for i, hidden_units in enumerate(n_hidden_units):
        hu, drop = hidden_units if isinstance(hidden_units, tuple) else (hidden_units, 0.0)
        downstream.add_module(f"linear_{i+1}", torch.nn.Linear(input_dim, hu))
        if drop > 0.0:
            downstream.add_module(f"drop_{i+1}", torch.nn.Dropout(drop))
        downstream.add_module(f"GELU_{i+1}", torch.nn.GELU())
        input_dim = hu
    downstream.add_module(f"linear_{len(n_hidden_units)+1}", torch.nn.Linear(input_dim, output_dim))
    return downstream
