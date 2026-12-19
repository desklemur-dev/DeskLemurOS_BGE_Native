"""Build-time overlay for the pinned llama.cpp BGE-M3 converter."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main():
    source = Path(sys.argv[1]).resolve(strict=True)
    converter = source / "convert_hf_to_gguf.py"
    sys.argv = [str(converter), *sys.argv[2:]]
    sys.path[:0] = [str(source), str(source / "gguf-py")]
    from conversion.bert import BertModel, XLMRobertaModel

    stock_modify = XLMRobertaModel.modify_tensors
    stock_metadata = XLMRobertaModel.set_gguf_parameters

    def full_positions(self, data_torch, name, bid):
        if name != "embeddings.position_embeddings.weight":
            yield from stock_modify(self, data_torch, name, bid)
            return
        if (self.hparams["pad_token_id"] != 1 or self._position_offset != 2
                or list(data_torch.shape) != [8194, 1024]):
            raise ValueError("Unexpected BGE-M3 position embedding contract")
        # Stock llama.cpp drops two rows and uses zero-based positions. Keep
        # the original tensor; the matched native bridge recreates HF positions.
        yield from BertModel.modify_tensors(self, data_torch, name, bid)

    def full_position_metadata(self):
        if self.hparams["max_position_embeddings"] != 8192:
            raise ValueError("Unexpected BGE-M3 context length")
        stock_metadata(self)
        self.gguf_writer.add_bool("desklemur.xlm_roberta.full_positions", True)

    XLMRobertaModel.modify_tensors = full_positions
    XLMRobertaModel.set_gguf_parameters = full_position_metadata
    runpy.run_path(str(converter), run_name="__main__")


if __name__ == "__main__":
    main()
