# How to Get VLM (Vision Language Model) Working

## Problem
The Moondream VLM has compatibility issues with current transformers library.

## Solution Options

### Option 1: Use Ollama + LLaVA (Recommended - Works Locally)

**Step 1: Install Ollama**
1. Download from: https://ollama.ai/download
2. Install and run Ollama

**Step 2: Install LLaVA model**
```bash
ollama run llava
```

**Step 3: Run the system**
```bash
python cafe_monitor_with_ollama.py
```

**Pros:**
- ✅ Works reliably
- ✅ Runs locally (no API costs)
- ✅ Good vision understanding
- ✅ Fast responses

**Cons:**
- Requires ~4GB disk space for model
- Needs decent RAM (8GB+)

---

### Option 2: Use OpenAI GPT-4 Vision (Cloud API)

If you have an OpenAI API key, I can create a version using GPT-4 Vision which gives excellent descriptions.

**Pros:**
- ✅ Best quality descriptions
- ✅ No local model needed

**Cons:**
- ❌ Costs money per API call
- ❌ Requires internet
- ❌ Needs API key

---

### Option 3: Fix Moondream (Advanced)

Wait for Moondream to update compatibility, or downgrade transformers library (risky).

---

## Current Status

**Working Now:**
- ✅ `cafe_monitor_simple.py` - Person tracking with text summaries (NO VLM)

**Ready to Use (needs Ollama):**
- ⏳ `cafe_monitor_with_ollama.py` - Full VLM with scene descriptions

**Not Working:**
- ❌ `cafe_monitor_with_vlm.py` - Moondream has compatibility issues

---

## Quick Start

**If you want VLM descriptions:**

1. Install Ollama: https://ollama.ai/download
2. Run: `ollama run llava`
3. Run: `python cafe_monitor_with_ollama.py`

**If you just want tracking (no VLM):**

1. Run: `python cafe_monitor_simple.py` (already working!)

---

## What VLM Adds

Instead of just:
```
- 11 people entered
- 10 people exited
- Currently 1 people inside
```

You get:
```
The cafe entrance shows a person standing near the doorway, 
appearing to be waiting. The lighting is bright and the area 
seems moderately busy with recent foot traffic.
```
