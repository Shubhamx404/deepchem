"""
Script to train OLMo-7B on HIV dataset using DeepChem.
"""
import os
import sys
import torch
import logging

# Workaround for missing dgl in some deepchem versions
# This prevents ModuleNotFoundError when importing deepchem.models.torch_models
try:
    import dgl
except ImportError:
    from unittest.mock import MagicMock
    class MockDGL(MagicMock):
        pass

    # Mock the dgl module and DGLGraph class
    dgl_mock = MockDGL()
    dgl_mock.DGLGraph = MockDGL
    sys.modules["dgl"] = dgl_mock

import deepchem as dc
from deepchem.molnet import load_hiv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_olmo_hiv")

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        TaskType
    )
    from deepchem.models.torch_models.olmo_model import OlmoModel
except ImportError:
    logger.error("This script requires transformers, peft, and bitsandbytes to be installed.")
    sys.exit(1)


def main():
    # 1. Load HIV Dataset
    logger.info("Loading HIV dataset...")
    # 'raw' featurizer keeps SMILES strings
    tasks, datasets, transformers = load_hiv(featurizer='raw', splitter='scaffold')
    train_dataset, valid_dataset, test_dataset = datasets

    # 2. Configure Model and Quantization
    model_id = "allenai/OLMo-7B"

    # Check if GPU is available for BitsAndBytes
    if torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        device_map = "auto"
    else:
        logger.warning("CUDA not available. BitsAndBytes 4-bit quantization might not work or be slow. Falling back to default loading.")
        bnb_config = None
        device_map = "cpu"

    logger.info(f"Loading model: {model_id}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            padding_side="right"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            trust_remote_code=True,
            device_map=device_map
        )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    # 3. Apply PEFT (LoRA)
    logger.info("Applying PEFT/LoRA...")
    if bnb_config:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=64,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. Initialize DeepChem Model
    logger.info("Initializing DeepChem OlmoModel...")
    # Wrap in OlmoModel
    # Note: TorchModel/HuggingFaceModel handles the training loop
    dc_model = OlmoModel(
        model=model,
        tokenizer=tokenizer,
        max_length=200,
        prompt_instruction="Classify whether the following chemical is active against HIV or not.",
        batch_size=4, # Adjust based on memory
        learning_rate=2e-4,
        log_frequency=10
    )

    # 5. Train
    # We use a small number of epochs for demonstration
    logger.info("Starting training...")
    # Using a smaller subset for quick demo if needed, but here we use full train_dataset
    # train_dataset = dc.data.NumpyDataset(train_dataset.X[:100], train_dataset.y[:100])

    loss = dc_model.fit(train_dataset, nb_epoch=1)
    logger.info(f"Training finished. Final average loss: {loss}")

    # 6. Inference (Generation)
    logger.info("Running inference on validation set...")
    # Pick a few samples
    sample_dataset = dc.data.NumpyDataset(valid_dataset.X[:5], valid_dataset.y[:5])

    predictions = dc_model.generate(sample_dataset)

    for i, (smiles, pred, label) in enumerate(zip(sample_dataset.X, predictions, sample_dataset.y)):
        label_str = "Yes" if label[0] == 1.0 else "No"
        logger.info(f"Sample {i+1}:")
        logger.info(f"  SMILES: {smiles}")
        logger.info(f"  True Label: {label_str}")
        logger.info(f"  Predicted: {pred}")

    # 7. Evaluate (Optional)
    # Note: 'evaluate' uses 'predict' which returns logits/loss/outputs depending on model.
    # OlmoModel._prepare_batch handles y=None differently, but evaluate passes dataset with y.
    # However, HuggingFaceModel evaluate computes metrics on predictions.
    # Since we are doing generation-based classification, standard metrics (ROC-AUC)
    # on generated text "Yes"/"No" require parsing.
    # Standard 'evaluate' might not work directly unless we implement predict to return probabilities for "Yes".

    logger.info("Done.")

if __name__ == "__main__":
    main()
