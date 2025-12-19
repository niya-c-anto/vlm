import sys
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load Moondream model (do this once, not per image)
model_id = "vikhyatk/moondream2"
revision = "2024-08-26"

print("Loading Moondream model... (this may take a moment)")
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    revision=revision,
    trust_remote_code=True,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map={"": "cuda"} if torch.cuda.is_available() else {"": "cpu"}
)

if torch.cuda.is_available():
    model = model.eval().cuda()
else:
    model = model.eval()

print("Model loaded successfully!\n")

def analyze_image(image_path, prompt="Describe what is happening at the cafe entrance."):
    """Analyze an image using Moondream VLM"""
    try:
        # Load and prepare image
        image = Image.open(image_path).convert("RGB")
        
        # Encode image using Moondream's encode_image method
        enc_image = model.encode_image(image)
        
        # Generate description
        description = model.answer_question(enc_image, prompt, tokenizer)
        
        return description
    except Exception as e:
        return f"Error analyzing image: {str(e)}"

# Main execution
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vlm_moondream.py <image_path> [optional_prompt]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Use custom prompt if provided, otherwise use default
    if len(sys.argv) >= 3:
        prompt = sys.argv[2]
    else:
        prompt = "Describe what is happening at the cafe entrance. How many people are visible?"
    
    description = analyze_image(image_path, prompt)
    print("VLM Output:", description)
