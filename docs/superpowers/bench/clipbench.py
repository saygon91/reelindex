"""CLIP indexing bench: sample frames -> embeddings -> text search. Measures throughput on MPS vs CPU."""
import sys, time, cv2, torch, numpy as np, open_clip

video, device = sys.argv[1], sys.argv[2]
sample_fps = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

t0 = time.time()
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()
t_load = time.time() - t0

# --- decode + sample frames
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, int(round(fps / sample_fps)))
frames, idx = [], 0
t0 = time.time()
while True:
    if not cap.grab():
        break
    if idx % step == 0:
        ok, f = cap.retrieve()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    idx += 1
cap.release()
t_decode = time.time() - t0
dur = idx / fps

# --- preprocess + embed
from PIL import Image
t0 = time.time()
batch = torch.stack([preprocess(Image.fromarray(f)) for f in frames]).to(device)
t_prep = time.time() - t0

t0 = time.time()
with torch.no_grad():
    emb = model.encode_image(batch)
    emb /= emb.norm(dim=-1, keepdim=True)
if device == "mps":
    torch.mps.synchronize()
t_embed = time.time() - t0

print(f"device={device}  video_dur={dur:.1f}s  frames_sampled={len(frames)}")
print(f"  model_load={t_load:.1f}s  decode={t_decode:.2f}s  preprocess={t_prep:.2f}s  embed={t_embed:.2f}s")
print(f"  embed rate = {len(frames)/t_embed:.1f} frames/s")
total = t_decode + t_prep + t_embed
print(f"  end-to-end (excl. model load) = {total:.2f}s -> {dur/total:.1f}x realtime @ {sample_fps}fps sampling")

# --- semantic search in Russian and English
queries = ["a wedding ceremony in a church", "people singing in a choir", "a crowd of people",
           "close-up of a face", "candles and gold decorations", "свадебная церемония", "толпа людей"]
with torch.no_grad():
    tf = model.encode_text(tokenizer(queries).to(device))
    tf /= tf.norm(dim=-1, keepdim=True)
    sims = (emb.float() @ tf.float().T).cpu().numpy()
print("\n  top-3 matching timestamps per query:")
for i, q in enumerate(queries):
    top = np.argsort(-sims[:, i])[:3]
    ts = ", ".join(f"{t/sample_fps:.0f}s({sims[t,i]:.3f})" for t in top)
    print(f"    {q:42} -> {ts}")
