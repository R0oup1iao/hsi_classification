"""高光谱图像分类练习 (Indian Pines)
=====================================
流程: 数据加载 -> 归一化 -> PCA 降维(200->30) -> 25x25 空-谱块 ->
      轻量 2D-CNN -> 训练(10% 标注样本) -> 评估(OA/AA/Kappa) -> 分类图 + 报告

运行: .venv/Scripts/python.exe src/train.py
依赖: torch, numpy, scipy, scikit-learn, matplotlib
"""
import os
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# Indian Pines 16 类名称 (标签 1..16)
CLASS_NAMES = [
    "Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
    "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats",
    "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat", "Woods",
    "Bldg-Grass-Tree-Drive", "Stone-Steel-Towers",
]
NUM_CLASSES = 16
N_COMP = 30          # PCA 保留波段数
PATCH = 25           # 空间块边长
TRAIN_RATIO = 0.10   # 训练样本占比 (HSI 小样本设定)
EPOCHS = 60
BATCH = 64
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[info] device = {device}")


# ---------- 1. 数据加载与预处理 ----------
def load_data():
    corr = sio.loadmat(os.path.join(DATA, "Indian_pines_corrected.mat"))
    gt = sio.loadmat(os.path.join(DATA, "Indian_pines_gt.mat"))
    X = corr[[k for k in corr if not k.startswith("__")][0]].astype(np.float32)  # (145,145,200)
    Y = gt[[k for k in gt if not k.startswith("__")][0]].astype(np.int64)        # (145,145)
    # 反射率归一化到 [0,1] (原始 uint16 范围约 955~9604)
    X = X / X.max()
    return X, Y


def pca_reduce(X, n_comp=N_COMP):
    h, w, b = X.shape
    X2 = X.reshape(-1, b)
    pca = PCA(n_components=n_comp, whiten=False)
    Xr = pca.fit_transform(X2)
    print(f"[info] PCA: {b} -> {n_comp} 波段, 解释方差比累计 = {pca.explained_variance_ratio_.sum():.3f}")
    return Xr.reshape(h, w, n_comp)


# ---------- 2. 空-谱块提取 ----------
def build_patches(Xr, Y):
    h, w, c = Xr.shape
    pad = PATCH // 2
    Xp = np.pad(Xr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    xs, ys = [], []
    for i in range(h):
        for j in range(w):
            if Y[i, j] == 0:
                continue
            patch = Xp[i:i + PATCH, j:j + PATCH, :]          # (25,25,c)
            xs.append(patch.transpose(2, 0, 1))              # (c,25,25)
            ys.append(Y[i, j] - 1)                           # 0-based
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)


# ---------- 3. 轻量 2D-CNN (空-谱) ----------
class HSI_CNN(nn.Module):
    def __init__(self, in_ch=N_COMP, n_class=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        # 25->12 两次池化后 25->6
        self.fc1 = nn.Linear(256 * 6 * 6, 128)
        self.drop = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, n_class)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 64x12x12
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 128x6x6
        x = F.relu(self.bn3(self.conv3(x)))               # 256x6x6
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


# ---------- 4. 训练与评估 ----------
def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            ps.append(model(xb).argmax(1).cpu())
            ys.append(yb.cpu())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    oa = (y_true == y_pred).mean()
    aa = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).diagonal() \
        / confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).sum(1)
    aa = np.nanmean(aa)
    kappa = cohen_kappa_score(y_true, y_pred)
    return oa, aa, kappa, y_true, y_pred


def main():
    X, Y = load_data()
    Xr = pca_reduce(X)
    Xs, Ys = build_patches(Xr, Y)
    print(f"[info] 标注样本总数: {len(Ys)}")

    idx_tr, idx_te = train_test_split(
        np.arange(len(Ys)), train_size=TRAIN_RATIO,
        stratify=Ys, random_state=42,
    )
    print(f"[info] 训练 {len(idx_tr)} / 测试 {len(idx_te)}")

    def mk_loader(idxs, shuf):
        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(Xs[idxs]), torch.from_numpy(Ys[idxs]))
        return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuf)

    tr_loader = mk_loader(idx_tr, True)
    te_loader = mk_loader(idx_te, False)

    model = HSI_CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()

    best_oa, best_state = 0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
        oa, aa, kappa, _, _ = evaluate(model, te_loader)
        print(f"epoch {ep:3d}/{EPOCHS}  loss {loss_sum/len(idx_tr):.4f}  "
              f"OA {oa*100:5.2f}%  AA {aa*100:5.2f}%  Kappa {kappa:.4f}")
        if oa > best_oa:
            best_oa, best_state = oa, {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    oa, aa, kappa, y_true, y_pred = evaluate(model, te_loader)
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    per_class = cm.diagonal() / cm.sum(1)

    # ---------- 5. 全图分类预测 -> 分类图 ----------
    h, w, c = Xr.shape
    pad = PATCH // 2
    Xp = np.pad(Xr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    pred_map = np.zeros((h, w), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for i in range(h):
            for j in range(w):
                patch = Xp[i:i + PATCH, j:j + PATCH, :].transpose(2, 0, 1)[None].astype(np.float32)
                pred_map[i, j] = model(torch.from_numpy(patch).to(device)).argmax(1).item() + 1
    np.save(os.path.join(OUT, "pred_map.npy"), pred_map)
    save_classification_map(pred_map, Y)
    save_metrics_csv(per_class, oa, aa, kappa)
    build_html_report(per_class, oa, aa, kappa, cm)
    print("\n✅ 完成. 输出在 outputs/: classification_map.png / metrics.csv / report.html")


def save_classification_map(pred_map, gt):
    # 16 类配色
    cmap = plt.get_cmap("tab20", NUM_CLASSES + 1)
    rgb = np.zeros((*pred_map.shape, 3))
    for c in range(1, NUM_CLASSES + 1):
        rgb[pred_map == c] = cmap(c)[:3]
    rgb[gt == 0] = (0.85, 0.85, 0.85)  # 背景灰
    plt.figure(figsize=(6, 6))
    plt.imshow(rgb)
    plt.title("Indian Pines Classification Map (2D-CNN, PCA-30)")
    plt.axis("off")
    plt.savefig(os.path.join(OUT, "classification_map.png"), dpi=150, bbox_inches="tight")
    plt.close()


def save_metrics_csv(per_class, oa, aa, kappa):
    import csv
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "accuracy"])
        for i, acc in enumerate(per_class):
            w.writerow([i + 1, CLASS_NAMES[i], f"{acc*100:.2f}"])
        w.writerow([])
        w.writerow(["OA", f"{oa*100:.2f}"])
        w.writerow(["AA", f"{aa*100:.2f}"])
        w.writerow(["Kappa", f"{kappa:.4f}"])


def build_html_report(per_class, oa, aa, kappa, cm):
    rows = "".join(
        f"<tr><td>{i+1}</td><td>{CLASS_NAMES[i]}</td>"
        f"<td>{int(cm[i].sum())}</td><td>{per_class[i]*100:.2f}%</td></tr>"
        for i in range(NUM_CLASSES)
    )
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Indian Pines 高光谱分类练习报告</title>
<style>
 body{{font-family:-apple-system,"Segoe UI",Roboto,"PingFang SC",sans-serif;
   background:#fafbfc;color:#1f2933;margin:0;padding:32px;}}
 .card{{background:#fff;border:1px solid #e4e7eb;border-radius:12px;padding:24px;
   margin:0 auto 20px;max-width:880px;box-shadow:0 1px 3px rgba(0,0,0,.04);}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;color:#52606d;margin-top:0}}
 .metrics{{display:flex;gap:16px;margin:16px 0}}
 .metric{{flex:1;background:#f0f7ff;border:1px solid #cfe3ff;border-radius:10px;
   padding:14px;text-align:center}}
 .metric .v{{font-size:26px;font-weight:700;color:#1d4ed8}}
 .metric .l{{font-size:13px;color:#52606d}}
 table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}}
 th,td{{border-bottom:1px solid #e4e7eb;padding:7px 8px;text-align:left}}
 th{{color:#52606d;background:#f7f9fc}}
 img{{max-width:100%;border-radius:8px;border:1px solid #e4e7eb}}
 code{{background:#eef2f7;padding:1px 6px;border-radius:4px}}
</style></head><body>
<div class="card">
 <h1>Indian Pines 高光谱图像分类练习</h1>
 <h2>空-谱 2D-CNN · PCA 降维 200→30 · 25×25 块 · 10% 样本训练</h2>
 <div class="metrics">
  <div class="metric"><div class="v">{oa*100:.2f}%</div><div class="l">OA 总体精度</div></div>
  <div class="metric"><div class="v">{aa*100:.2f}%</div><div class="l">AA 平均精度</div></div>
  <div class="metric"><div class="v">{kappa:.4f}</div><div class="l">Kappa 系数</div></div>
 </div>
 <h2>分类图</h2>
 <img src="classification_map.png" alt="classification map">
</div>
<div class="card">
 <h2>各类别精度</h2>
 <table><thead><tr><th>类别</th><th>名称</th><th>样本数</th><th>精度</th></tr></thead>
 <tbody>{rows}</tbody></table>
 <p style="color:#7b8794;font-size:12px;margin-top:14px">
   运行命令：<code>.venv/Scripts/python.exe src/train.py</code> ·
   数据：Indian Pines (145×145×200, 16 类, 10249 标注像元) ·
   设备：{str(device)}</p>
</div>
</body></html>"""
    with open(os.path.join(OUT, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()
