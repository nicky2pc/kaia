"""
A GGUF of a NeMo transducer for transcribe.cpp, turned into the GGUF of the same model for NeMo-Speech.cpp.
The names of the tensors and of the settings differ. The weights are the same, except that a few convolutions change their type.
"""
import base64
import re
from pathlib import Path
import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter, dequantize, quantize
from sentencepiece import sentencepiece_model_pb2

LSTM = 'decoder.prediction.dec_rnn.lstm'

# The names in transcribe.cpp and in NeMo, replaced one after another
TENSOR_NAMES = (
    (r'^enc\.blocks\.', 'encoder.layers.'),
    (r'^enc\.', 'encoder.'),
    (r'\.norm_ff(\d)\.', r'.norm_feed_forward\1.'),
    (r'\.ff(\d)\.', r'.feed_forward\1.'),
    (r'\.norm_attn\.', '.norm_self_att.'),
    (r'\.attn\.', '.self_attn.'),
    (r'\.(point|depth)wise(\d?)\.', r'.\1wise_conv\2.'),
    (r'\.bn\.', '.batch_norm.'),
    (r'^pred\.embed\.', 'decoder.prediction.embed.'),
    (r'^pred\.lstm\.(\d)\.Wx$', rf'{LSTM}.ih_l\1.weight'),
    (r'^pred\.lstm\.(\d)\.Wh$', rf'{LSTM}.hh_l\1.weight'),
    (r'^pred\.lstm\.(\d)\.bias$', rf'{LSTM}.ih_l\1.bias'),
    (r'^joint\.out\.', 'joint.joint_net.2.'),
    (r'^prompt\.mlp\.', 'prompt_kernel.'),
)


def is_for_transcribe_cpp(path: str | Path) -> bool:
    return any(name.startswith('stt.') for name in GGUFReader(path).fields)


def convert(source: str | Path, target: str | Path):
    model = GGUFReader(source)

    def read(name: str):
        return model.fields[name].contents()

    left, right = (read(f'stt.parakeet.encoder.conv_context_{side}') for side in ('left', 'right'))
    if read('stt.parakeet.head_kind') != 'rnnt' or left != right:
        raise ValueError(f'{source}: only a transducer that hears a recording as a whole can be converted')
    writer = GGUFWriter(target, arch='asr')
    writer.add_string('general.name', read('stt.variant'))
    writer.add_string('asr.head_type', read('stt.parakeet.head_kind'))
    _write_encoder(writer, lambda name: read(f'stt.parakeet.encoder.{name}'))
    _write_frontend(writer, lambda name: read(f'stt.frontend.{name}'))
    _write_transducer(writer, lambda name: read(f'stt.parakeet.{name}'))
    _write_tokenizer(writer, lambda name: read(f'tokenizer.ggml.{name}'), read('stt.parakeet.predictor.vocab') - 1)
    for tensor in model.tensors:
        _write_tensor(writer, tensor)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_encoder(writer: GGUFWriter, read):
    size, positions = read('d_model'), read('pos_emb_max_len')
    settings = dict(
        d_model=size, n_layers=read('n_layers'), n_heads=read('n_heads'), d_ff=read('d_ff'), conv_kernel_size=read('conv_kernel'),
        subsampling_factor=read('subsampling_factor'), subsampling_conv_channels=read('subsampling_channels'), pos_emb_max_len=positions,
    )
    for name, value in settings.items():
        writer.add_uint32(f'asr.encoder.{name}', value)
    writer.add_bool('asr.encoder.xscaling', read('xscaling'))
    writer.add_bool('asr.encoder.use_bias', read('use_bias'))
    writer.add_string('asr.encoder.conv_norm', read('conv_norm_type'))
    # The settings of the streams are left out: without them, the engine takes the model for one that hears only whole recordings

    # The relative positional encoding of NeMo, from positions - 1 to -(positions - 1)
    angles = np.arange(positions - 1, -positions, -1)[:, None] * np.exp(np.arange(0, size, 2) * -(np.log(10000) / size))
    encoding = np.stack([np.sin(angles), np.cos(angles)], axis=-1).reshape(len(angles), size)
    writer.add_tensor('encoder.pos_enc.pe', encoding.astype(np.float32))


def _write_frontend(writer: GGUFWriter, read):
    rate, n_fft, n_mels = read('sample_rate'), read('n_fft'), read('num_mels')
    writer.add_uint32('asr.encoder.feat_in', n_mels)
    writer.add_uint32('asr.preprocessor.sample_rate', rate)
    writer.add_float32('asr.preprocessor.window_size', read('win_length') / rate)
    writer.add_float32('asr.preprocessor.window_stride', read('hop_length') / rate)
    writer.add_uint32('asr.preprocessor.n_fft', n_fft)
    writer.add_uint32('asr.preprocessor.features', n_mels)
    writer.add_string('asr.preprocessor.normalize', read('normalize'))
    writer.add_float32('asr.preprocessor.preemph', read('pre_emphasis'))
    writer.add_bool('asr.preprocessor.stft_center_window', True)
    writer.add_bool('asr.preprocessor.hann_periodic', False)
    writer.add_bool('asr.preprocessor.mask_invalid_frames', True)
    writer.add_tensor('preprocessor.fb', _mel_filters(rate, n_fft, n_mels, read('f_min'), read('f_max')))


def _mel_filters(rate: int, n_fft: int, n_mels: int, lowest: float, highest: float) -> np.ndarray:
    """`librosa.filters.mel` with its default Slaney scale: linear up to 1000 Hz, which is 15 mels, then logarithmic"""
    step = np.log(6.4) / 27

    def to_mel(hertz: float) -> float:
        return hertz * 3 / 200 if hertz < 1000 else 15 + np.log(hertz / 1000) / step

    mels = np.linspace(to_mel(lowest), to_mel(highest), n_mels + 2)
    edges = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(step * (mels - 15)))
    ramps = edges[:, None] - np.linspace(0, rate / 2, n_fft // 2 + 1)
    widths = np.diff(edges)[:, None]
    triangles = np.maximum(0, np.minimum(-ramps[:-2] / widths[:-1], ramps[2:] / widths[1:]))
    return (triangles * 2 / (edges[2:] - edges[:-2])[:, None]).astype(np.float32)


def _write_transducer(writer: GGUFWriter, read):
    vocabulary = read('predictor.vocab')
    settings = dict(
        vocab_size=vocabulary, blank_id=vocabulary - 1, pred_embed_dim=read('predictor.hidden'), pred_hidden=read('predictor.hidden'),
        pred_num_layers=read('predictor.n_layers'), joint_dim=read('joint.hidden'), max_symbols_per_step=10,
        num_prompts=read('prompt.num_prompts'),
    )
    for name, value in settings.items():
        writer.add_uint32(f'asr.rnnt.{name}', value)
    languages = zip(read('prompt.dictionary.locales'), read('prompt.dictionary.indices'))
    writer.add_array('asr.rnnt.prompt_dictionary', [f'{locale}:{index}' for locale, index in languages])


def _write_tokenizer(writer: GGUFWriter, read, size: int):
    """`size` is the number of the tokens without the blank"""
    model = sentencepiece_model_pb2.ModelProto()
    for token, score, kind in list(zip(read('tokens'), read('scores'), read('token_type')))[:size]:
        model.pieces.add(piece=token, score=score, type=kind)
    model.trainer_spec.model_type = model.trainer_spec.BPE
    model.trainer_spec.vocab_size = size
    model.trainer_spec.bos_id = model.trainer_spec.eos_id = -1
    model.normalizer_spec.remove_extra_whitespaces = False
    writer.add_array('asr.tokenizer.vocab', [piece.piece for piece in model.pieces])
    writer.add_string('asr.tokenizer.spm_model', base64.b64encode(model.SerializeToString()).decode())


def _write_tensor(writer: GGUFWriter, tensor):
    name, data, kind = tensor.name, tensor.data, tensor.tensor_type
    for pattern, replacement in TENSOR_NAMES:
        name = re.sub(pattern, replacement, name)
    if re.search(r'pointwise_conv\d\.weight$', name):  # a matrix in the engine
        kind = GGMLQuantizationType.Q8_0
        data = quantize(dequantize(data, tensor.tensor_type).squeeze(-1), kind)
    elif re.search(r'(pre_encode\.conv\.\d|depthwise_conv)\.weight$', name):
        kind = GGMLQuantizationType.F16
        data = dequantize(data, tensor.tensor_type).astype(np.float16)
    writer.add_tensor(name, np.array(data), raw_dtype=kind)
    if name.startswith(f'{LSTM}.ih_') and name.endswith('.bias'):  # transcribe.cpp keeps the sum of the two biases
        writer.add_tensor(name.replace('.ih_', '.hh_'), np.zeros_like(data), raw_dtype=kind)
