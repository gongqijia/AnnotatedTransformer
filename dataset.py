import pyarrow.parquet as pq
import torch
import argparse
from pathlib import Path
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import IterableDataset, DataLoader
from tokenizer import build_tokenizer

def encode_parquet_files(source_dir, output_dir, tok, *, train_only=False):
    """
    Iterable, use the pretrained tokenizer to generate one piece of src and tgt ids and their lengths
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    paths = sorted(source_dir.glob("*.parquet"))
    if train_only:
        train_paths = [path for path in paths if path.name.startswith("train")]
        paths = train_paths or [
            path for path in paths if not path.name.startswith(("validation", "valid", "val", "test"))
        ]

    for path in paths:
        parquet_file = pq.ParquetFile(path)
        src = []
        tgt = []
        for batch in parquet_file.iter_batches(batch_size=2048, columns=["translation"]):
            pairs = []
            for row in batch.to_pylist():
                translation = row["translation"]
                if (translation and translation.get("de") and translation.get("en")):
                   pairs.append(translation)
            src = tok.encode_batch([pair["de"] for pair in pairs])
            tgt = tok.encode_batch([pair["en"] for pair in pairs])
            for de, en in zip(src, tgt):
                yield{
                    "src_ids": de.ids,
                    "tgt_ids": en.ids,
                    "src_len": len(de.ids),
                    "tgt_len": len(en.ids),
                    "max_len": max(len(de.ids),len(en.ids))
                }
        

class Batch(IterableDataset):
    """
    Iterable, returns batches of src and tgt data from buffer
    """
    def __init__(self, source_dir, output_dir, buffer_size, batch_size, tok, *, train_only=False):
        super().__init__()
        if batch_size <= 0 or buffer_size <= 0 or buffer_size % batch_size != 0:
            raise ValueError("buffer_size must be a positive multiple of a positive batch_size")
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.tok = tok
        self.train_only = train_only

    def __iter__(self):
        records = encode_parquet_files(
            self.source_dir, self.output_dir, self.tok, train_only=self.train_only
        )
        buffer = []
        for record in records:
            buffer.append(record)
            if len(buffer) >= self.buffer_size:
                buffer.sort(key=lambda r: r["max_len"])
                for i in range(0,len(buffer), self.batch_size):
                    yield buffer[i:i+self.batch_size]
                buffer = []

        if buffer:
            buffer.sort(key=lambda r: r["max_len"])
            for i in range(0,len(buffer), self.batch_size):
                yield buffer[i:i+self.batch_size]        


class TransformerLoader(DataLoader):
    """
    Form data ready for loading as the shape of (batchsize, max_len)
    """
    def __init__(self, dataset, pad_id):
        self.pad_id = pad_id
        super().__init__(dataset, batch_size=None, collate_fn=self.pad_batch)

    def pad_batch(self, records):
        src_sequences = [torch.tensor(record["src_ids"], dtype=torch.long)  
                         for record in records]
        tgt_sequences = [torch.tensor(record["tgt_ids"], dtype=torch.long)  
                         for record in records]
        src = pad_sequence(src_sequences, batch_first=True, padding_value=self.pad_id)
        tgt_full = pad_sequence(tgt_sequences, batch_first=True, padding_value=self.pad_id)
        return src, tgt_full


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_dir", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    args = parser.parse_args()

    tok = build_tokenizer(args.corpus_dir, args.tokenizer_path)


            

