"""
АЛАА — Mongolian LLM Trainer
Optimized for NVIDIA RTX 3060 (12GB VRAM) using Unsloth

Prerequisites (Linux / WSL2 on Windows):
1. Install PyTorch with CUDA:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
2. Install Unsloth and dependencies:
   pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   pip install --no-deps trl peft accelerate bitsandbytes
3. Run this script!
"""

import os, json, gc
import torch
from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

# ── 1. Configuration ──────────────────────────────────────────────────────────
MAX_SEQ_LENGTH = 2048 # Increased context window!
DTYPE = torch.bfloat16 # RTX 3060 natively supports this (Ampere architecture)
LOAD_IN_4BIT = True
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "./alaa-mn-lora"
GGUF_DIR = "./alaa-mn-gguf"

SYSTEM_PROMPT = (
    "Чиний нэр бол Алаа. Чи бол төрөлх монгол хэлтэй, өндөр мэдлэгтэй "
    "хиймэл оюун ухаан. Чамайг ажиллуулж буй хүнд туслах нь чиний үүрэг.\n\n"
    "ДҮРМҮҮД:\n"
    "1. Зөвхөн цэвэр, зөв дүрэмтэй Монгол хэлээр хариулна.\n"
    "2. Мэдэхгүй зүйл байвал үнэнээсээ хэлнэ. Худал мэдээлэл зохиохгүй.\n"
    "3. Товч бөгөөд тодорхой ярина. Үг давтахгүй."
)

SEED_DATA = [
    {"user": "Сайн байна уу?", "assistant": "Сайн байна уу! Би Алаа. Танд юугаар туслах вэ?"},
    {"user": "Чи хэн бэ?", "assistant": "Би бол Алаа. Монгол хэлээр ярьдаг хиймэл оюун ухааны туслах юм."},
    {"user": "Монгол улсын нийслэл хаана вэ?", "assistant": "Монгол улсын нийслэл бол Улаанбаатар хот юм. Улсын төв хэсэгт Туул голын хөндийд оршдог."},
    {"user": "Чингис хаан хэн бэ?", "assistant": "Чингис хаан бол Их Монгол Улсыг үндэслэгч, XIII зууны алдарт удирдагч юм."},
    {"user": "Наадам гэж юу вэ?", "assistant": "Наадам бол монголчуудын хамгийн том уламжлалт баяр юм. Жил бүрийн 7 сарын 11-13-нд бөх, морь уралдаан, сур харвааны гурван наадмыг зохион байгуулдаг."},
    {"user": "1 дээр 1 нэмвэл хэд вэ?", "assistant": "1 + 1 = 2."},
    {"user": "Монгол хэл дээр 'hello' гэж юу гэдэг вэ?", "assistant": "Монгол хэлээр 'hello' гэдгийг 'Сайн байна уу' гэж хэлдэг."},
    {"user": "Python хэл дээр 'Сайн байна уу' гэж хэвлэх код бич", "assistant": "Python хэл дээр:\n\nprint(\"Сайн байна уу\")\n\nЭнэ нь консол дээр 'Сайн байна уу' гэж хэвлэнэ."},
    {"user": "Баярлалаа", "assistant": "Зүгээр зүгээр! Туслах зүйл байвал хэлнэ үү."},
    {"user": "Чи юу хийж чадах вэ?", "assistant": "Би Монгол хэлээр ярилцах, асуултад хариулах, тооцоолол хийх, мэдээлэл өгөх зэрэг зүйлд тусалж чадна."},
]

# ── 2. Load Model & Tokenizer via Unsloth ─────────────────────────────────────
print("\n🧠 Loading Qwen2.5-3B via Unsloth...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)

# Apply LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=128,
    lora_dropout=0, # Unsloth is highly optimized for 0 dropout
    bias="none",
    use_gradient_checkpointing="unsloth", # Massive VRAM savings
    random_state=3407,
)

# ── 3. Prepare Dataset ────────────────────────────────────────────────────────
print("\n📥 Loading entire Aya Halh Mongolian Collection...")
try:
    # No more MAX_ROWS cap! We take it all.
    aya = load_dataset("CohereLabs/aya_collection_language_split", "halh_mongolian", split="train")
    aya_examples = [{"user": r["inputs"], "assistant": r["targets"]} for r in aya if r["inputs"].strip() and r["targets"].strip()]
    print(f"✅ Loaded {len(aya_examples)} Aya examples!")
except Exception as e:
    print(f"⚠️ Failed to load Aya dataset: {e}")
    aya_examples = []

all_examples = SEED_DATA + aya_examples

print("🔧 Formatting dataset with Qwen2.5 chat template...")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

formatted = []
for ex in all_examples:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["user"]},
        {"role": "assistant", "content": ex["assistant"]},
    ]
    formatted.append({"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)})

dataset = Dataset.from_list(formatted).shuffle(seed=42)
print(f"📊 Total training examples ready: {len(dataset)}")

# ── 4. Train Model ────────────────────────────────────────────────────────────
print("\n🚀 Starting training...")
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    packing=False,
    num_train_epochs=3, # 3 Epochs over the FULL dataset
    per_device_train_batch_size=2, # 12GB VRAM can comfortably handle batch size 2 with Unsloth
    gradient_accumulation_steps=4, # Effective batch size 8
    learning_rate=2e-4,
    fp16=False,
    bf16=True, # 🔥 Native BFloat16 enabled for Ampere!
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=sft_config,
)

trainer.train()
print("✅ Training complete!")

# ── 5. Export to GGUF ─────────────────────────────────────────────────────────
print("\n💾 Exporting model to GGUF format...")
try:
    # Unsloth makes exporting to GGUF incredibly easy. 
    # This automatically merges LoRA and quantizes to 4-bit (q4_k_m)
    model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method="q4_k_m")
    print(f"🎉 GGUF export complete! Check the {GGUF_DIR} folder.")
except Exception as e:
    print(f"⚠️ Automatic GGUF export failed: {e}. Saving standard LoRA instead.")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
