import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from miles_plugins.models.qwen3_8_next.ops.ple import Qwen38NextFrozenNGramEmbedding


def _checkpoint(path: Path, dtype: torch.dtype, *, offset: int = 0) -> str:
    path.mkdir()
    prefix = "model.language_model.layers.1.ple.ple_embedding"
    tensors = {
        f"{prefix}.layer_multipliers": torch.tensor([1, 3]),
        f"{prefix}.ngram_heads_vocab_sizes": torch.tensor([4]),
        f"{prefix}.ngram_heads_offsets": torch.tensor([offset]),
        f"{prefix}.ngram_embedding.shard_0.weight": torch.arange(8).reshape(4, 2).to(dtype),
    }
    save_file(tensors, path / "model.safetensors")
    index = {"weight_map": {name: "model.safetensors" for name in tensors}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return str(path)


def _embedding(hf_checkpoint: str, ref_load: str | None) -> Qwen38NextFrozenNGramEmbedding:
    config = SimpleNamespace(
        qwen3_8_next_hf_checkpoint=hf_checkpoint,
        qwen3_8_next_ple_ref_load=ref_load,
        qwen3_8_next_ngram_size=2,
        qwen3_8_next_heads_per_ngram=1,
        qwen3_8_next_ple_embed_dim=2,
        qwen3_8_next_split_ngram_parts=1,
    )
    # Only the GPU gather needs pinned memory.
    empty = torch.empty
    with patch.object(torch, "empty", lambda *args, **kwargs: empty(*args, **(kwargs | {"pin_memory": False}))):
        return Qwen38NextFrozenNGramEmbedding(config, layer_number=2)


def test_fp8_rollout_loads_frozen_table_and_hash_metadata_from_bf16_reference(tmp_path: Path) -> None:
    rollout = _checkpoint(tmp_path / "rollout", torch.float8_e4m3fn, offset=1)
    trainer = _checkpoint(tmp_path / "trainer", torch.bfloat16)
    embedding = _embedding(rollout, trainer)

    assert embedding.ngram_heads_offsets.item() == 0
    assert not embedding._loaded
    embedding.load_from_hf(embedding._hf_checkpoint)
    torch.testing.assert_close(embedding.table, torch.arange(8).reshape(4, 2).to(torch.bfloat16))


def test_bf16_rollout_keeps_its_own_table(tmp_path: Path) -> None:
    rollout = _checkpoint(tmp_path / "rollout", torch.bfloat16)
    other = _checkpoint(tmp_path / "reference", torch.bfloat16, offset=1)
    assert _embedding(rollout, other).ngram_heads_offsets.item() == 0


def test_megatron_reference_has_no_frozen_table(tmp_path: Path) -> None:
    ref = tmp_path / "torch_dist"
    ref.mkdir()
    (ref / "latest_checkpointed_iteration.txt").write_text("release")
    bf16 = _checkpoint(tmp_path / "bf16", torch.bfloat16)
    assert _embedding(bf16, str(ref))._hf_checkpoint == bf16


@pytest.mark.parametrize("reference", [None, "torch_dist", "fp8"])
def test_quantized_table_requires_a_bf16_source(tmp_path: Path, reference: str | None) -> None:
    fp8 = _checkpoint(tmp_path / "fp8", torch.float8_e4m3fn)
    (tmp_path / "torch_dist").mkdir()
    ref = str(tmp_path / reference) if reference else None
    with pytest.raises(ValueError, match="BF16.*--ref-load"):
        _embedding(fp8, ref)


def test_same_size_wrong_dtype_is_rejected(tmp_path: Path) -> None:
    bf16 = _checkpoint(tmp_path / "bf16", torch.bfloat16)
    embedding = _embedding(bf16, None)
    fp16 = _checkpoint(tmp_path / "fp16", torch.float16)
    with pytest.raises(ValueError, match="F16"):
        embedding.load_from_hf(fp16)
    assert not embedding._loaded


def test_truncated_table_cannot_be_marked_loaded(tmp_path: Path) -> None:
    bf16 = _checkpoint(tmp_path / "bf16", torch.bfloat16)
    embedding = _embedding(bf16, None)
    file = tmp_path / "bf16" / "model.safetensors"
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(EOFError, match="shard_0"):
        embedding.load_from_hf(bf16)
    assert not embedding._loaded
