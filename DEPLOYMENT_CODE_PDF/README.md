# Green AI – Ready-to-Run Deforestation Change Detection

This project package already includes the Forest-Change dataset's paired satellite images and change masks.
For each sample, the input RGB tile is the absolute pixel difference between image A (earlier) and image B (later); its matching label is the dataset's change mask. The compact U-Net is trained for binary pixel segmentation.

## Run on Windows with VS Code
1. Open this extracted project folder in VS Code.
2. Open Terminal > New Terminal.
3. Run: `.\RUN_PROJECT.bat`
4. Wait for training to finish. The Streamlit dashboard opens; upload a satellite pair or use included sample images.

The batch file installs Python dependencies, trains the model, evaluates on the held-out test split, and launches the dashboard. Internet is required for first-time package installation. Python 3.10–3.12 recommended.

The dashboard lets you upload an earlier and later RGB satellite tile, builds the difference input, and shows predicted change mask/overlay. Dataset masks are included for training/evaluation. Predictions are a research prototype, not authoritative deforestation mapping.


## Local Llama 3 recommendation assistant
The dashboard includes an optional LLM recommendation section after both satellite images have been uploaded and the U-Net inference has run. It calls Ollama on this computer; no cloud API key is used.

1. Install Ollama for Windows from https://ollama.com/download.
2. Open a NEW PowerShell terminal and run: `ollama pull llama3.2:3b`
3. Ensure Ollama is running (the Ollama desktop app normally runs the local service). If needed, run `ollama serve` in a terminal and leave it open.
4. Start this Streamlit app as usual: `py -m streamlit run app.py`.
5. Upload both matching satellite images A and B. Click **Generate conservation recommendations**.

The LLM receives the U-Net output summary and produces cautious recommendations. It does not perform image detection itself. The local Ollama service is available at `http://localhost:11434`.
