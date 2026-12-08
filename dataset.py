from pathlib import Path
from tokenizers import Tokenizer
import pyarrow.parquet as pq

tok = Tokenizer.from_file("/data02/run01/scv9339/wmt14/de-en/de-en-tokenizer.json")

def encode_parquet_files(source_dir, output_dir):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    for path in sorted(source_dir.glob("*.parquet")):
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
                    "tgt_len": len(en.ids)
                }



            

