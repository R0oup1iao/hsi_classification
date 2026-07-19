"""构建交互式高光谱分类报告 (自包含 HTML)
=================================================
读取: data/Indian_pines_corrected.mat, data/Indian_pines_gt.mat,
      outputs/pred_map.npy, outputs/metrics.csv
产出: outputs/report.html  (单文件, 离线可用)

面板:
  1) 真彩色合成 (R/G/B 波段)
  2) 假彩色 CIR 合成 (NIR/R/G, 植被发红)
  3) 200 波段灰度滑块 (演示"高光谱"= 同场景多波段)
  4) Ground Truth (真值标注)
  5) 预测分类图

交互:
  - hover 任意像元 -> 显示 行列坐标 + 该像元 200 波段光谱曲线
  - hover GT/预测图 -> 显示中文类别 (预测图额外显示对/错)
  - 共享 16 类配色图例

运行: .venv/Scripts/python.exe src/build_report.py
"""
import os
import io
import csv
import base64
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")

# 16 类: 英文名 / 中文名
CLASS_EN = [
    "Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
    "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats",
    "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat", "Woods",
    "Bldg-Grass-Tree-Drive", "Stone-Steel-Towers",
]
CLASS_ZH = [
    "苜蓿", "玉米-免耕", "玉米-少耕", "玉米", "草地-牧场",
    "草地-林木", "草地-刈割牧场", "干草-成垄", "燕麦",
    "大豆-免耕", "大豆-少耕", "大豆-中耕", "小麦", "树林",
    "建筑-草-树-道路", "石钢塔",
]
NUM_CLASSES = 16

# 真彩色 / 假彩色 使用的波段索引 (AVIRIS 200 波段, 约 400-2500nm)
# 可见光段无水汽剔除, 近似: B~470nm G~540nm R~630nm NIR~800nm
B_BLUE, B_GREEN, B_RED, B_NIR = 7, 14, 23, 45


def load():
    corr = sio.loadmat(os.path.join(DATA, "Indian_pines_corrected.mat"))
    gt = sio.loadmat(os.path.join(DATA, "Indian_pines_gt.mat"))
    X = corr[[k for k in corr if not k.startswith("__")][0]].astype(np.float32)  # (145,145,200)
    Y = gt[[k for k in gt if not k.startswith("__")][0]].astype(np.int64)        # (145,145)
    pred = np.load(os.path.join(OUT, "pred_map.npy")).astype(np.int64)           # (145,145)
    return X, Y, pred


def stretch(img, lo=2, hi=98):
    """按百分位拉伸到 0-255 uint8, 提升可视对比度"""
    a, b = np.percentile(img, [lo, hi])
    if b <= a:
        b = a + 1e-6
    out = np.clip((img - a) / (b - a), 0, 1) * 255
    return out.astype(np.uint8)


def rgb_png_b64(X, r, g, b):
    """由三个波段合成 RGB, 返回 base64 PNG"""
    from PIL import Image
    R = stretch(X[:, :, r]); G = stretch(X[:, :, g]); B = stretch(X[:, :, b])
    rgb = np.dstack([R, G, B])
    im = Image.fromarray(rgb, "RGB")
    buf = io.BytesIO(); im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def rgb_png_b64_mpl(X, r, g, b):
    """无 PIL 时用 matplotlib 存 PNG"""
    import matplotlib.pyplot as plt
    R = stretch(X[:, :, r]); G = stretch(X[:, :, g]); B = stretch(X[:, :, b])
    rgb = np.dstack([R, G, B]).astype(np.float32) / 255.0
    buf = io.BytesIO()
    plt.imsave(buf, rgb, format="png")
    return base64.b64encode(buf.getvalue()).decode()


def make_rgb(X, r, g, b):
    try:
        return rgb_png_b64(X, r, g, b)
    except Exception:
        return rgb_png_b64_mpl(X, r, g, b)


def build():
    X, Y, pred = load()
    H, W, Bn = X.shape
    print(f"[info] cube {X.shape}, gt classes {sorted(np.unique(Y).tolist())}")

    # ---- 1. 真/假彩色合成 ----
    true_b64 = make_rgb(X, B_RED, B_GREEN, B_BLUE)
    cir_b64 = make_rgb(X, B_NIR, B_RED, B_GREEN)
    print("[info] 真彩色/假彩色合成完成")

    # ---- 2. 200 波段 cube: 全局缩放到 uint8 (保光谱形状) + 每波段百分位用于显示拉伸 ----
    gmax = float(X.max())
    cube_u8 = np.clip(X / gmax * 255.0, 0, 255).astype(np.uint8)  # (H,W,B) 全局缩放
    # 每波段 2/98 百分位 (基于全局 uint8) 供前端显示拉伸
    lo = np.percentile(cube_u8.reshape(-1, Bn), 2, axis=0).astype(np.uint8)
    hi = np.percentile(cube_u8.reshape(-1, Bn), 98, axis=0).astype(np.uint8)
    # 波段优先展平 [b][i][j] 便于前端按波段切片
    cube_bji = np.transpose(cube_u8, (2, 0, 1)).copy()  # (B,H,W)
    cube_b64 = base64.b64encode(cube_bji.tobytes()).decode()
    lo_b64 = base64.b64encode(lo.tobytes()).decode()
    hi_b64 = base64.b64encode(hi.tobytes()).decode()
    print(f"[info] cube base64 大小: {len(cube_b64)/1e6:.2f} MB")

    # ---- 3. gt / pred 数组 ----
    gt_b64 = base64.b64encode(Y.astype(np.uint8).tobytes()).decode()
    pred_b64 = base64.b64encode(pred.astype(np.uint8).tobytes()).decode()

    # ---- 4. 近似波长轴 (400-2500nm, 剔除水汽后近似) ----
    wl_full = np.linspace(400, 2500, 220)
    drop = list(range(103, 108)) + list(range(149, 163)) + [219]  # 近似水汽波段
    keep = [i for i in range(220) if i not in drop][:Bn]
    wl = np.round(wl_full[keep]).astype(int).tolist()

    # ---- 5. 16 类配色 (tab20) -> hex ----
    cmap = matplotlib.colormaps["tab20"].resampled(NUM_CLASSES + 1)
    colors = []
    for c in range(1, NUM_CLASSES + 1):
        r, g, b, _ = cmap(c)
        colors.append("#%02x%02x%02x" % (int(r*255), int(g*255), int(b*255)))

    # ---- 6. 读 metrics.csv ----
    oa = aa = kappa = None
    per_class = {}
    mp = os.path.join(OUT, "metrics.csv")
    if os.path.exists(mp):
        with open(mp, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                if row[0] == "OA":
                    oa = row[1]
                elif row[0] == "AA":
                    aa = row[1]
                elif row[0] == "Kappa":
                    kappa = row[1]
                elif row[0].isdigit():
                    per_class[int(row[0])] = row[2]

    # 逐类精度 (前端表格用)
    per_class_list = [per_class.get(i + 1, "-") for i in range(NUM_CLASSES)]

    html = render_html(
        H, W, Bn, true_b64, cir_b64, cube_b64, lo_b64, hi_b64,
        gt_b64, pred_b64, wl, colors, CLASS_ZH, CLASS_EN,
        oa, aa, kappa, per_class_list,
    )
    outp = os.path.join(OUT, "report.html")
    with open(outp, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[ok] 报告写入 {outp} ({os.path.getsize(outp)/1e6:.2f} MB)")


def render_html(H, W, Bn, true_b64, cir_b64, cube_b64, lo_b64, hi_b64,
                gt_b64, pred_b64, wl, colors, zh, en,
                oa, aa, kappa, per_class):
    import json
    colors_js = json.dumps(colors, ensure_ascii=False)
    zh_js = json.dumps(zh, ensure_ascii=False)
    en_js = json.dumps(en, ensure_ascii=False)
    wl_js = json.dumps(wl)
    legend = "".join(
        f'<div class="lg"><span class="sw" style="background:{colors[i]}"></span>'
        f'<span>{i+1}. {zh[i]}</span></div>' for i in range(NUM_CLASSES)
    )
    rows = "".join(
        f"<tr><td>{i+1}</td><td>{zh[i]}</td><td style='color:#8a94a6'>{en[i]}</td>"
        f"<td>{per_class[i]}%</td></tr>" for i in range(NUM_CLASSES)
    )
    oa = oa or "-"; aa = aa or "-"; kappa = kappa or "-"

    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Indian Pines 高光谱交互报告</title>
<style>
 :root{{--bg:#f6f8fb;--card:#fff;--bd:#e3e8ef;--tx:#1f2933;--mut:#6b7684;--ac:#1d4ed8}}
 *{{box-sizing:border-box}}
 body{{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
   background:var(--bg);color:var(--tx);margin:0;padding:28px;line-height:1.6}}
 .wrap{{max-width:1080px;margin:0 auto}}
 .card{{background:var(--card);border:1px solid var(--bd);border-radius:14px;
   padding:22px 24px;margin-bottom:20px}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;color:var(--mut);margin:0 0 14px;font-weight:500}}
 h3{{font-size:15px;margin:0 0 10px}}
 .metrics{{display:flex;gap:14px;margin:14px 0 4px}}
 .metric{{flex:1;background:#eef4ff;border:1px solid #cfe0ff;border-radius:10px;padding:12px;text-align:center}}
 .metric .v{{font-size:24px;font-weight:600;color:var(--ac)}} .metric .l{{font-size:12px;color:var(--mut)}}
 .grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:18px}}
 @media(max-width:760px){{.grid{{grid-template-columns:1fr}}}}
 .panel{{border:1px solid var(--bd);border-radius:12px;padding:14px;background:#fcfdff}}
 .panel .tt{{font-size:14px;font-weight:500;margin-bottom:2px}}
 .panel .sub{{font-size:12px;color:var(--mut);margin-bottom:10px}}
 canvas{{width:100%;image-rendering:pixelated;border-radius:8px;border:1px solid var(--bd);
   background:#eef0f3;cursor:crosshair;display:block}}
 .slider{{display:flex;align-items:center;gap:10px;margin-top:10px;font-size:12px;color:var(--mut)}}
 .slider input{{flex:1}}
 .bandval{{font-variant-numeric:tabular-nums;color:var(--tx);min-width:150px}}
 .legend{{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:6px}}
 .lg{{display:flex;align-items:center;gap:6px;font-size:12px}}
 .sw{{width:13px;height:13px;border-radius:3px;display:inline-block;border:1px solid rgba(0,0,0,.15)}}
 #tip{{position:absolute;pointer-events:none;background:rgba(20,26,38,.94);color:#fff;
   border-radius:8px;padding:8px 10px;font-size:12px;z-index:99;display:none;max-width:280px;
   box-shadow:0 4px 14px rgba(0,0,0,.25)}}
 #tip .h{{font-weight:600;margin-bottom:2px}} #tip .ok{{color:#4ade80}} #tip .no{{color:#f87171}}
 #spec{{margin-top:6px;background:#0f1522;border-radius:6px}}
 table{{width:100%;border-collapse:collapse;font-size:13px}}
 th,td{{border-bottom:1px solid var(--bd);padding:6px 8px;text-align:left}}
 th{{color:var(--mut);background:#f4f7fb}} code{{background:#eef2f7;padding:1px 6px;border-radius:4px}}
 .hint{{font-size:12px;color:var(--mut);margin-top:8px}}
</style></head><body><div class="wrap">

<div class="card">
 <h1>Indian Pines 高光谱图像 · 交互式认知报告</h1>
 <h2>空-谱 2D-CNN · PCA 200→30 · 25×25 块 · 10% 样本训练</h2>
 <div class="metrics">
  <div class="metric"><div class="v">{oa}%</div><div class="l">OA 总体精度</div></div>
  <div class="metric"><div class="v">{aa}%</div><div class="l">AA 平均精度</div></div>
  <div class="metric"><div class="v">{kappa}</div><div class="l">Kappa 系数</div></div>
 </div>
 <p class="hint">把鼠标移到任意图像上 → 显示该像元的<b>行列坐标、真值/预测中文类别、200 波段光谱曲线</b>。这块地是 1992 年美国印第安纳州的一片农业区（AVIRIS 航空成像光谱仪，145×145 像元，200 波段，约 400–2500nm）。</p>
</div>

<div class="card">
 <h3>四联视图：从"看图"到"读谱"</h3>
 <div class="grid">
  <div class="panel">
   <div class="tt">① 真彩色合成</div>
   <div class="sub">R/G/B ≈ 630/540/470nm，接近肉眼所见</div>
   <canvas id="cvTrue" width="{W}" height="{H}"></canvas>
  </div>
  <div class="panel">
   <div class="tt">② 假彩色 CIR 合成</div>
   <div class="sub">NIR/R/G，健康植被强反射近红外 → 发红</div>
   <canvas id="cvCir" width="{W}" height="{H}"></canvas>
  </div>
  <div class="panel">
   <div class="tt">③ 单波段灰度（拖动看 200 通道）</div>
   <div class="sub">高光谱 = 同一场景的 200 张灰度图</div>
   <canvas id="cvBand" width="{W}" height="{H}"></canvas>
   <div class="slider">
    <span>波段</span>
    <input id="bandSld" type="range" min="1" max="{Bn}" value="30">
    <span class="bandval" id="bandLbl"></span>
   </div>
  </div>
  <div class="panel">
   <div class="tt">④ Ground Truth 真值</div>
   <div class="sub">人工标注的地物类别（灰=未标注背景）</div>
   <canvas id="cvGt" width="{W}" height="{H}"></canvas>
  </div>
  <div class="panel">
   <div class="tt">⑤ 模型预测分类图</div>
   <div class="sub">hover 看预测类别与对错</div>
   <canvas id="cvPred" width="{W}" height="{H}"></canvas>
  </div>
  <div class="panel">
   <div class="tt">图例（16 类）</div>
   <div class="sub">配色与 ④⑤ 一致</div>
   <div class="legend">{legend}</div>
  </div>
 </div>
</div>

<div class="card">
 <h3>各类别精度</h3>
 <table><thead><tr><th>#</th><th>中文类别</th><th>英文名</th><th>精度</th></tr></thead>
 <tbody>{rows}</tbody></table>
 <p class="hint">数据：Indian Pines（145×145×200，16 类，10249 标注像元）· 运行：<code>.venv/Scripts/python.exe src/build_report.py</code></p>
</div>

</div>
<div id="tip"></div>

<img id="imgTrue" style="display:none" src="data:image/png;base64,{true_b64}">
<img id="imgCir" style="display:none" src="data:image/png;base64,{cir_b64}">

<script>
const H={H}, W={W}, Bn={Bn};
const COLORS={colors_js}, ZH={zh_js}, EN={en_js}, WL={wl_js};

function b64ToU8(s){{const bin=atob(s);const u=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}}
const CUBE=b64ToU8("{cube_b64}");   // (B,H,W) 全局缩放 uint8
const LO=b64ToU8("{lo_b64}"), HI=b64ToU8("{hi_b64}");
const GT=b64ToU8("{gt_b64}"), PRED=b64ToU8("{pred_b64}");

// 上色 gt/pred 到 canvas
function drawLabel(cv, arr){{
  const ctx=cv.getContext("2d"), img=ctx.createImageData(W,H), d=img.data;
  for(let p=0;p<W*H;p++){{
    const c=arr[p]; let r=217,g=217,b=217;   // 背景灰
    if(c>=1&&c<=16){{const hx=COLORS[c-1];
      r=parseInt(hx.substr(1,2),16);g=parseInt(hx.substr(3,2),16);b=parseInt(hx.substr(5,2),16);}}
    d[p*4]=r;d[p*4+1]=g;d[p*4+2]=b;d[p*4+3]=255;
  }}
  ctx.putImageData(img,0,0);
}}
// 单波段灰度 (0-based band index) + 每波段拉伸
function drawBand(bi){{
  const cv=document.getElementById("cvBand"),ctx=cv.getContext("2d");
  const img=ctx.createImageData(W,H),d=img.data;
  const lo=LO[bi],hi=Math.max(HI[bi],lo+1),base=bi*W*H;
  for(let p=0;p<W*H;p++){{
    let v=CUBE[base+p]; v=Math.max(0,Math.min(255,(v-lo)/(hi-lo)*255));
    d[p*4]=v;d[p*4+1]=v;d[p*4+2]=v;d[p*4+3]=255;
  }}
  ctx.putImageData(img,0,0);
  document.getElementById("bandLbl").textContent="第 "+(bi+1)+" 波段 · ≈"+WL[bi]+" nm";
}}
// RGB 图 (真/假彩色) 从内嵌 <img> 画到 canvas 以便 hover
function drawImg(cvId, imgId){{
  const cv=document.getElementById(cvId), im=document.getElementById(imgId);
  const go=()=>cv.getContext("2d").drawImage(im,0,0,W,H);
  if(im.complete) go(); else im.onload=go;
}}

drawLabel(document.getElementById("cvGt"), GT);
drawLabel(document.getElementById("cvPred"), PRED);
drawBand(29);
drawImg("cvTrue","imgTrue"); drawImg("cvCir","imgCir");

const sld=document.getElementById("bandSld");
sld.addEventListener("input",e=>drawBand(parseInt(e.target.value)-1));

// ---- hover tooltip + 光谱曲线 ----
const tip=document.getElementById("tip");
function specSVG(i,j){{
  const n=Bn, wpx=250, hpx=90, pad=6;
  // 取该像元光谱 (全局缩放 uint8, 保形状)
  let ys=new Array(n), mx=1;
  for(let b=0;b<n;b++){{const v=CUBE[b*W*H+i*W+j]; ys[b]=v; if(v>mx)mx=v;}}
  let pts="";
  for(let b=0;b<n;b++){{
    const x=pad+b/(n-1)*(wpx-2*pad);
    const y=hpx-pad-ys[b]/mx*(hpx-2*pad);
    pts+=(b?" ":"")+x.toFixed(1)+","+y.toFixed(1);
  }}
  return '<svg id="spec" width="'+wpx+'" height="'+hpx+'"><polyline fill="none" '+
    'stroke="#6ea8ff" stroke-width="1.4" points="'+pts+'"/>'+
    '<text x="6" y="12" fill="#8ea3c0" font-size="10">光谱曲线 (400→2500nm)</text></svg>';
}}
function bind(cvId, mode){{
  const cv=document.getElementById(cvId);
  cv.addEventListener("mousemove",ev=>{{
    const r=cv.getBoundingClientRect();
    const j=Math.floor((ev.clientX-r.left)/r.width*W);
    const i=Math.floor((ev.clientY-r.top)/r.height*H);
    if(i<0||i>=H||j<0||j>=W){{tip.style.display="none";return;}}
    const p=i*W+j, gtc=GT[p], pdc=PRED[p];
    let head="像元 ("+i+", "+j+")";
    let body="";
    if(mode==="pred"){{
      const ok=(gtc>0&&gtc===pdc);
      body='预测：<b style="color:'+COLORS[(pdc-1+16)%16]+'">'+ZH[pdc-1]+'</b>';
      if(gtc>0){{body+='<br>真值：'+ZH[gtc-1]+
        '<br><span class="'+(ok?'ok':'no')+'">'+(ok?'✓ 正确':'✗ 错分')+'</span>';}}
      else{{body+='<br><span style="color:#9aa6b8">真值：未标注背景</span>';}}
    }} else if(mode==="gt"){{
      body = gtc>0 ? ('真值：<b>'+ZH[gtc-1]+'</b>') : '<span style="color:#9aa6b8">未标注背景</span>';
    }} else {{
      body = gtc>0 ? ('地物：'+ZH[gtc-1]) : '<span style="color:#9aa6b8">未标注背景</span>';
    }}
    tip.innerHTML='<div class="h">'+head+'</div>'+body+specSVG(i,j);
    tip.style.display="block";
    let x=ev.clientX+14, y=ev.clientY+14;
    if(x+290>innerWidth)x=ev.clientX-290; if(y+150>innerHeight)y=ev.clientY-150;
    tip.style.left=x+"px"; tip.style.top=y+"px";
  }});
  cv.addEventListener("mouseleave",()=>tip.style.display="none");
}}
bind("cvTrue","view"); bind("cvCir","view"); bind("cvBand","view");
bind("cvGt","gt"); bind("cvPred","pred");
</script>
</body></html>"""


if __name__ == "__main__":
    build()
