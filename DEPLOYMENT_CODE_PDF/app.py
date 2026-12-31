from pathlib import Path
import time
import streamlit as st
import numpy as np
from PIL import Image
import torch
import requests
import matplotlib.pyplot as plt
from models.unet_model import UNet
from energy_monitor import EnergyMonitor

st.set_page_config(page_title="Green AI | Deforestation Monitor", page_icon="🌳", layout="wide")

# Dashboard styling: forest-green navigation, soft cards, and a map-focused workspace.
st.markdown("""
<style>
:root { --forest:#1f5d43; --leaf:#7da86a; --ink:#26352d; --muted:#718076; --paper:#f4f7f2; }
.stApp { background:var(--paper); color:var(--ink); }
.block-container { padding-top:1.25rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#173f31; }
[data-testid="stSidebar"] * { color:#edf5e9 !important; }
.brand { display:flex; gap:12px; align-items:center; padding:8px 0 24px; }
.brand-icon { background:#d7ead0; color:#1f5d43; border-radius:50%; width:42px;height:42px;display:flex;align-items:center;justify-content:center;font-size:23px; }
.brand-title { font-weight:750; font-size:18px; line-height:1.15; }
.brand-sub { font-size:11px; opacity:.72; margin-top:4px; }
.navitem { padding:11px 13px; margin:5px 0; border-radius:10px; color:#e5f1df; }
.navitem.active { background:#2d624b; font-weight:700; }
.page-title { font-size:29px; font-weight:750; color:#26392d; margin-bottom:2px; }
.page-sub { color:#7a887d; font-size:13px; margin-bottom:18px; }
.card { background:white; border:1px solid #e6ece3; border-radius:15px; padding:18px 20px; box-shadow:0 4px 18px rgba(30,70,45,.045); }
.card-title { font-weight:700; color:#304638; margin-bottom:12px; }
.small-label { font-size:12px; color:#849186; }
.kpi { font-size:27px; font-weight:750; color:#2a6447; }
.badge { display:inline-block; background:#e6f2df; color:#3e754d; border-radius:20px; padding:4px 10px; font-size:11px; font-weight:700; }
hr { border-color:#e6ece3; }
div.stButton > button[kind="primary"] { background:#2b6548; border-color:#2b6548; border-radius:9px; }
div.stButton > button { border-radius:9px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""<div class="brand"><div class="brand-icon">🌳</div><div><div class="brand-title">Green AI</div><div class="brand-sub">FOREST CHANGE INTELLIGENCE</div></div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="navitem active">▦ &nbsp; Deforestation Monitor</div><div class="navitem">◫ &nbsp; Layers & Analysis</div><div class="navitem">▣ &nbsp; Projects</div><div class="navitem">◷ &nbsp; History</div><div class="navitem">♧ &nbsp; Green AI Monitoring</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("LOCAL AI WORKSPACE")
    st.markdown('<span class="badge">U-Net · Ollama · Llama 3.2</span>', unsafe_allow_html=True)
    st.caption("Prototype dashboard — results require verification.")

CHECKPOINT = Path("checkpoints/best_unet.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model(path):
    ck = torch.load(path, map_location=device)
    model = UNet().to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, int(ck.get("image_size", 256)), ck.get("best_val_dice")

st.markdown('<div class="page-title">Deforestation Monitor</div><div class="page-sub">Satellite change detection · Forest cover insights · Local conservation recommendations</div>', unsafe_allow_html=True)
if not CHECKPOINT.exists():
    st.error("Trained checkpoint not found. Run RUN_PROJECT.bat first.")
    st.stop()
model, size, best_dice = load_model(str(CHECKPOINT))

with st.container():
    st.markdown('<div class="card"><div class="card-title">Satellite image pair</div><span class="small-label">Choose matched earlier and later images to compare forest change over time.</span>', unsafe_allow_html=True)
    u1, u2 = st.columns(2)
    with u1: before_file = st.file_uploader("Earlier satellite image (A)", type=["png","jpg","jpeg"], key="before")
    with u2: after_file = st.file_uploader("Later satellite image (B)", type=["png","jpg","jpeg"], key="after")
    st.markdown('</div>', unsafe_allow_html=True)

if before_file and after_file:
    before = Image.open(before_file).convert("RGB")
    after = Image.open(after_file).convert("RGB")
    if before.size != after.size:
        st.error("Please upload images with matching dimensions.")
        st.stop()
    before_r = before.resize((size,size), Image.Resampling.BILINEAR)
    after_r = after.resize((size,size), Image.Resampling.BILINEAR)
    diff = np.abs(np.asarray(after_r,dtype=np.int16)-np.asarray(before_r,dtype=np.int16)).astype(np.uint8)
    tensor = torch.from_numpy(diff.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).to(device)
    monitor=EnergyMonitor(); monitor.start(); start=time.perf_counter()
    with torch.no_grad(): probs=torch.sigmoid(model(tensor))[0,0].cpu().numpy()
    seconds=time.perf_counter()-start; metrics=monitor.stop()
    mask=(probs>=0.5).astype(np.uint8)*255
    overlay=np.asarray(after_r).copy(); overlay[mask>0]=(255,40,40)
    changed=float((mask>0).mean()*100)

    # Main monitor map: actual later image with a colorful prediction overlay.
    rgb=np.asarray(after_r).copy()
    heat=np.zeros((size,size,4), dtype=np.float32)
    heat[probs>=0.5]=[1.0,0.24,0.12,0.72]
    heat[(probs>=0.25)&(probs<0.5)]=[0.95,0.72,0.20,0.38]
    map_img=Image.fromarray(rgb)
    heat_img=Image.fromarray((heat*255).astype(np.uint8), "RGBA")
    map_img=Image.alpha_composite(map_img.convert("RGBA"), heat_img).convert("RGB")

    left, right = st.columns([2.15, .85], gap="large")
    with left:
        st.markdown('<div class="card"><div class="card-title">Satellite change map <span class="badge">MODEL OVERLAY</span></div>', unsafe_allow_html=True)
        st.image(map_img, use_container_width=True)
        st.caption("Warm-color overlay marks pixels predicted as changed. This is a model visualization, not a confirmed deforestation map.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><div class="card-title">Analysis results</div><span class="small-label">Predicted changed pixels</span><div class="kpi">%.2f%%</div><span class="badge">Change detected · model estimate</span><hr><span class="small-label">Forest / change distribution</span></div>' % changed, unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(3.2,2.3))
        ax.pie([max(0,100-changed), changed], startangle=90, counterclock=False,
               colors=["#86ad70","#e58b58"], wedgeprops=dict(width=.32, edgecolor="white"))
        ax.text(0,0,"%.2f%%\nchange" % changed, ha="center", va="center", fontsize=12, color="#304638")
        ax.axis("equal"); fig.patch.set_alpha(0)
        st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.markdown('<div class="card"><div class="card-title">Compliance status</div><span class="small-label">Review recommended</span><div class="kpi" style="font-size:20px">Needs verification</div><span class="small-label">Validate predictions with ground checks and reliable imagery.</span></div>', unsafe_allow_html=True)

    st.markdown("### Change analysis")
    v1,v2,v3,v4,v5=st.columns(5)
    images=[before_r,after_r,Image.fromarray(diff),Image.fromarray(mask),Image.fromarray(overlay)]
    captions=["Earlier image","Later image","Difference input","Predicted mask","Red overlay"]
    for col,img,cap in zip([v1,v2,v3,v4,v5],images,captions):
        with col:
            st.markdown('<div class="card"><div class="small-label">%s</div>' % cap, unsafe_allow_html=True)
            st.image(img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Green AI monitoring")
    m1,m2,m3,m4=st.columns(4)
    with m1: st.markdown('<div class="card"><span class="small-label">Inference time</span><div class="kpi">%.3f s</div></div>' % seconds, unsafe_allow_html=True)
    with m2: st.markdown('<div class="card"><span class="small-label">Compute device</span><div class="kpi" style="font-size:22px">%s</div></div>' % str(device).upper(), unsafe_allow_html=True)
    with m3: st.markdown('<div class="card"><span class="small-label">RAM change</span><div class="kpi">%.1f MB</div></div>' % metrics.get("ram_change_mb",0), unsafe_allow_html=True)
    with m4: st.markdown('<div class="card"><span class="small-label">Estimated CO₂</span><div class="kpi" style="font-size:21px">%.2e kg</div></div>' % metrics.get("estimated_co2_kg",0), unsafe_allow_html=True)
    with st.expander("View detailed system monitoring readings"):
        st.json(metrics)
    st.caption("Research prototype. Pixel percentage is not a real-world area estimate without geospatial calibration.")
    if best_dice is not None: st.caption(f"Best validation Dice: {best_dice:.4f}")

    st.markdown("### 🌱 Forest conservation intelligence")
    st.markdown('<div class="card"><div class="card-title">LLM Forest Conservation Recommendation Assistant</div><span class="small-label">Powered by local Llama 3.2 through Ollama. Detection summary is sent only to the local model on this computer.</span></div>', unsafe_allow_html=True)
    model_name = st.text_input("Local Llama model", value="llama3.2:3b", help="Use the exact model name installed in Ollama.")
    if st.button("🌱 Generate conservation recommendations", type="primary"):
        summary = (
            f"Satellite change-detection model output: predicted changed pixels = {changed:.2f}%; "
            f"inference time = {seconds:.3f} seconds; device = {str(device)}; best validation Dice = {best_dice}. "
            "Changed-pixel percentage is a model output, not a calibrated land-area measurement."
        )
        prompt = (
            "You are a careful forest-conservation recommendation assistant. Use only the supplied model summary. "
            "Do not claim deforestation is confirmed. Explain uncertainty and give practical conservation recommendations. "
            "Recommend field verification and comparison with reliable multi-date satellite imagery. "
            "Do not invent locations, causes, hectares, or statistics. Provide a brief assessment, 4 numbered actions, and verification note.\n\n" + summary
        )
        try:
            with st.spinner("Asking local Llama model..."):
                response=requests.post("http://localhost:11434/api/generate",json={"model":model_name.strip(),"prompt":prompt,"stream":False},timeout=180)
                response.raise_for_status()
                answer=response.json().get("response","").strip()
            if answer:
                st.markdown('<div class="card"><div class="card-title">LLM recommendations</div>', unsafe_allow_html=True)
                st.markdown(answer)
                st.markdown('</div>', unsafe_allow_html=True)
            else: st.error("The local Llama model returned an empty response.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to Ollama. Start the Ollama app, then try again.")
        except requests.exceptions.Timeout:
            st.error("Llama took too long. Try again or use a smaller installed model.")
        except Exception as exc:
            st.error(f"LLM request failed: {exc}")
            st.info("Check that Ollama is running and that the selected model is installed.")
else:
    st.markdown('<div class="card"><div class="card-title">Your analysis workspace is ready</div><span class="small-label">Upload both matching satellite images above to populate the map, analysis panel, monitoring metrics and Llama conservation assistant.</span></div>', unsafe_allow_html=True)
