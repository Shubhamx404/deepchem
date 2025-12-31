import logging
from typing import Any, Tuple, List, Optional, Union

import torch
import numpy as np
from deepchem.models.torch_models.hf_models import HuggingFaceModel

logger = logging.getLogger(__name__)


class OlmoModel(HuggingFaceModel):
    """
    A wrapper class for OLMo (or other Causal LM) models with PEFT/LoRA support.

    This class adapts the HuggingFaceModel to support instruction tuning
    datasets where the input is a prompt and the label is the completion,
    with the prompt part masked out in the loss calculation.
    """

    def __init__(self,
                 model,
                 tokenizer,
                 max_length: int = 200,
                 prompt_instruction: str = "Classify whether the following chemical is active against HIV or not.",
                 **kwargs):
        """
        Parameters
        ----------
        model: PreTrainedModel
            The HuggingFace model to wrap.
        tokenizer: PreTrainedTokenizer
            The tokenizer.
        max_length: int
            Maximum sequence length for tokenization.
        prompt_instruction: str
            The instruction text to use in the prompt.
        """
        # We don't pass task='mlm' or others because we handle Causal LM manually
        super().__init__(model=model, tokenizer=tokenizer, task=None, **kwargs)
        self.max_length = max_length
        self.prompt_instruction = prompt_instruction
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id

    def _prepare_batch(self, batch: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
        """
        Prepares a batch for Causal LM training.

        Batch comes as (X, y, w).
        X: SMILES strings (or other input text)
        y: Labels (0/1 for classification, but we convert to text "Yes"/"No")
        """
        smiles_batch, y, w = batch

        inputs_list = []
        labels_list = []

        for i, smiles in enumerate(smiles_batch):
            if isinstance(smiles, (np.str_, str)):
                pass
            else:
                smiles = str(smiles)

            # Construct Instruction Prompt
            prompt_start = (
                "### Instruction:\n"
                f"{self.prompt_instruction}\n\n"
                "### Input:\n"
                f"{smiles}\n\n"
                "### Response:\n"
            )

            if y is not None:
                # Training/Validation
                # y is typically (batch_size, n_tasks).
                label_val = y[i]
                if isinstance(label_val, (np.ndarray, list, torch.Tensor)):
                    if len(label_val) > 0:
                        label_val = label_val[0]

                # Convert label to float then check value
                try:
                    # Assuming binary classification 0/1
                    is_active = float(label_val) == 1.0
                except (ValueError, TypeError):
                    is_active = False  # Default or handle error

                answer = "Yes" if is_active else "No"
                full_text = prompt_start + answer + self.tokenizer.eos_token

                # Tokenize full text
                tokenized = self.tokenizer(
                    full_text,
                    truncation=True,
                    max_length=self.max_length,
                    padding="max_length",
                    return_tensors="pt"
                )

                input_ids = tokenized["input_ids"].squeeze(0)
                attention_mask = tokenized["attention_mask"].squeeze(0)
                labels = input_ids.clone()

                # Mask the prompt part
                prompt_tokenized = self.tokenizer(
                    prompt_start,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )
                prompt_len = prompt_tokenized["input_ids"].shape[1]

                if prompt_len < len(labels):
                    labels[:prompt_len] = -100

                labels[labels == self.pad_token_id] = -100

                inputs_list.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask
                })
                labels_list.append(labels)

            else:
                # Inference (Prediction)
                tokenized = self.tokenizer(
                    prompt_start,
                    truncation=True,
                    max_length=self.max_length,
                    padding="max_length",
                    return_tensors="pt"
                )
                inputs_list.append({
                    "input_ids": tokenized["input_ids"].squeeze(0),
                    "attention_mask": tokenized["attention_mask"].squeeze(0)
                })

        input_ids = torch.stack([x["input_ids"] for x in inputs_list]).to(self.device)
        attention_mask = torch.stack([x["attention_mask"] for x in inputs_list]).to(self.device)

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        if y is not None and len(labels_list) > 0:
            labels = torch.stack(labels_list).to(self.device)
            inputs["labels"] = labels
            # Return (inputs, None, w) because loss is computed internally by model
            return inputs, None, w
        else:
            return inputs, None, w

    def generate(self, dataset, generate_kwargs: Optional[dict] = None) -> List[str]:
        """
        Generates responses for the dataset.

        Parameters
        ----------
        dataset: dc.data.Dataset
            Dataset to generate predictions for.
        generate_kwargs: dict, optional
            Arguments to pass to model.generate().

        Returns
        -------
        List[str]
            List of generated responses (e.g. "Yes" or "No").
        """
        self.model.eval()
        predictions = []
        if generate_kwargs is None:
            generate_kwargs = {"max_new_tokens": 10}

        # Switch to left padding for generation if not already set
        original_padding_side = self.tokenizer.padding_side
        if original_padding_side != "left":
            self.tokenizer.padding_side = "left"

        try:
            for batch in dataset.iterbatches(batch_size=self.batch_size, deterministic=True, pad_batches=False):
                inputs, _, _ = self._prepare_batch((batch[0], None, batch[2]))

                with torch.no_grad():
                    outputs = self.model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        pad_token_id=self.pad_token_id,
                        **generate_kwargs
                    )

                decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

                separator = "### Response:\n"
                for text in decoded:
                    if separator in text:
                        resp = text.split(separator)[1].strip()
                    else:
                        resp = text.strip()
                    predictions.append(resp)
        finally:
            # Restore original padding side
            self.tokenizer.padding_side = original_padding_side

        return predictions
