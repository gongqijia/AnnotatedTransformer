import pyarrow.parquet as pq
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.processors import TemplateProcessing

data_path = Path("/data02/run01/scv9339/wmt14/de-en")

def training_data(data_dir):
    """
    Generator function that yields training data from Parquet files.
    """
    data_dir = Path(data_dir)
    for path in sorted(data_dir.glob("*.parquet")):
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=2048, columns=["translation"]):
            text = []
            for row in batch.to_pylist():
                pair = row["translation"]
                if pair.get("en") and pair.get("de"):
                    text.append(pair["en"])
                    text.append(pair["de"])
            if text:
                yield text

def count_items(corpus_dir, batch_size=2048):
    """
    Record how many batches are there in the corpus.
    """
    corpus_dir = Path(corpus_dir)
    count = 0
    for path in sorted(corpus_dir.glob("*.parquet")):
        n_rows = pq.ParquetFile(path).metadata.num_rows
        count += (n_rows + batch_size - 1) // batch_size
    return count

def build_tokenizer(corpus_dir, vocab_size=37000):
    """
    Build a tokenizer from the training data in the specified directory.
    """
    corpus_dir = Path(corpus_dir)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, 
        min_frequency=2,
        special_tokens=["<unk>", "<pad>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=True
        )
    
    tok.train_from_iterator(training_data(corpus_dir), trainer=trainer, length=count_items(corpus_dir))

    bos_id, eos_id = tok.token_to_id("<s>"), tok.token_to_id("</s>")
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> $B:1 </s>:1",
        special_tokens=[("<s>", bos_id), ("</s>", eos_id)],
    )

    tok.save(str(corpus_dir/"de-en-tokenizer.json"))
    
    return tok


"""
train the tokenizer to form a shared vocabulary for both languages, saved as de-en-tokenizer.json
"""
if __name__ == "__main__":
    tokenizer = build_tokenizer(data_path, vocab_size=37000)
    print("Tokenizer built and saved to de-en-tokenizer.json")