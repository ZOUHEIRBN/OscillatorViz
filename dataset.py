import torch

from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader

from datasets import load_dataset

import io
import sentencepiece as spm

class Dataset(TorchDataset):

    def __init__(
        self, sequences, labels,
        vocab_size, num_classes
    ):

        self.sequences = [
            torch.as_tensor(seq, dtype=torch.long)
            for seq in sequences
        ]

        self.labels = torch.as_tensor(
            labels, dtype=torch.long
        )

        self.vocab_size = vocab_size
        self.num_classes = num_classes

        if len(self.sequences) != len(self.labels):
            raise ValueError("Dataset size mismatch.")

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return self.sequences[index], self.labels[index]
    
    @staticmethod
    def __collate__(batch):
        sequences, labels = zip(*batch)

        return list(sequences), torch.stack(labels)

    def get_loader(self, batch_size=None, shuffle=False):

        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.__collate__
        )


class SyntheticDataset(Dataset):

    def __init__(
        self,
        n_pairs=5000,
        seq_len=8,
        vocab_size=8000,
        seed=42
    ):

        generator = torch.Generator().manual_seed(seed)

        fillers = torch.randint(
            46, vocab_size,
            (n_pairs, seq_len - 2),
            generator=generator
        )

        class_0 = torch.cat([
            torch.tensor([[12, 45]]).repeat(n_pairs, 1),
            fillers
        ], dim=1)

        class_1 = torch.cat([
            torch.tensor([[45, 12]]).repeat(n_pairs, 1),
            fillers
        ], dim=1)

        sequences = torch.cat([
            class_0, class_1
        ])

        labels = torch.cat([
            torch.zeros(n_pairs, dtype=torch.long),
            torch.ones(n_pairs, dtype=torch.long)
        ])

        super().__init__(
            sequences=sequences,
            labels=labels,
            vocab_size=vocab_size,
            num_classes=2
        )

class TextDataset(Dataset):

    def __init__(
        self,
        texts,
        labels,
        vocab_size=8000,
        num_classes=2,
        tokenizer=None,
        model_type="unigram"
    ):

        texts = list(texts)

        self.tokenizer = (
            tokenizer if tokenizer is not None
            else self.train_tokenizer(
                texts,
                vocab_size,
                model_type
            )
        )

        sequences = [
            self.tokenizer.encode(text, out_type=int)
            for text in texts
        ]

        if any(len(seq) == 0 for seq in sequences):
            raise ValueError("Empty token sequence detected.")

        super().__init__(
            sequences=sequences,
            labels=labels,
            vocab_size=self.tokenizer.get_piece_size(),
            num_classes=num_classes
        )

    # ==========================================
    # TOKENIZATION
    # ==========================================

    @staticmethod
    def train_tokenizer(texts, vocab_size, model_type):

        buffer = io.BytesIO()

        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(texts),
            model_writer=buffer,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=1.0,
            hard_vocab_limit=False,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1
        )

        return spm.SentencePieceProcessor(
            model_proto=buffer.getvalue()
        )

    def encode(self, text):
        return self.tokenizer.encode(text, out_type=int)

    def decode(self, ids):
        return self.tokenizer.decode(list(ids))

    @classmethod
    def load_hf_dataset(
        cls,
        dataset_id="stanfordnlp/sst2",
        vocab_size=8000,
        train_size=2000,
        seed=42
    ):

        print(f"Loading {dataset_id}...", flush=True)

        dataset = load_dataset(dataset_id)

        print("Dataset loaded successfully.", flush=True)

        train = dataset["train"]
        val = dataset["validation"]

        if train_size is not None:
            train = train.shuffle(seed=seed).select(
                range(min(train_size, len(train)))
            )

        print(f"Training examples: {len(train)}", flush=True)
        print(f"Validation examples: {len(val)}", flush=True)

        print("Training tokenizer and encoding training data...",
            flush=True)

        train_dataset = cls(
            texts=train["sentence"],
            labels=train["label"],
            vocab_size=vocab_size,
            num_classes=train.features["label"].num_classes
        )

        print(f"Vocabulary size: {train_dataset.vocab_size}",
            flush=True)

        print("Encoding validation data...", flush=True)

        val_dataset = cls(
            texts=val["sentence"],
            labels=val["label"],
            tokenizer=train_dataset.tokenizer,
            num_classes=train_dataset.num_classes
        )

        print("Datasets ready.", flush=True)

        return train_dataset, val_dataset