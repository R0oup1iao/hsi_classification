"""下载 Indian Pines 高光谱数据集（多镜像自动切换 + UA + SSL 兜底）。

Indian Pines: 145x145 空间，200 波段，16 类地物（含 6 类农作物子类）。
文件:
  - Indian_pines_corrected.mat : 反射率数据 (145,145,200) float
  - Indian_pines_gt.mat        : 真值标签   (145,145)   int (0=背景)
"""
import os
import ssl
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

# 每个文件的多镜像候选（按顺序尝试）
HF = "https://huggingface.co/datasets/danaroth/indian_pines/resolve/main"
CANDIDATES = {
    "Indian_pines_corrected.mat": [
        f"{HF}/Indian_pines_corrected.mat",
        "https://raw.githubusercontent.com/anishamg/Hyperspectral-Image-Classification/master/Indian_pines_corrected.mat",
        "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
    ],
    "Indian_pines_gt.mat": [
        f"{HF}/Indian_pines_gt.mat?download=1",
        f"{HF}/Indian_pines_gt.mat",
        "https://raw.githubusercontent.com/anishamg/Hyperspectral-Image-Classification/master/Indian_pines_gt.mat",
        "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
    ],
}


def _ctx():
    try:
        return ssl.create_default_context()
    except Exception:
        return ssl._create_unverified_context()


def fetch(url):
    """返回 bytes；失败抛异常。"""
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, context=_ctx(), timeout=60) as r:
            return r.read()
    except ssl.SSLError:
        with urllib.request.urlopen(
            req, context=ssl._create_unverified_context(), timeout=60
        ) as r:
            return r.read()


def download_one(name, urls):
    dst = os.path.join(DATA_DIR, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
        print(f"[skip] {name} 已存在 ({os.path.getsize(dst)/1e6:.2f} MB)")
        return True
    for url in urls:
        try:
            print(f"[get ] {name} <- {url}")
            data = fetch(url)
            if data[:30].lower().startswith(b"version https://git-lfs"):
                print(f"       ⚠ 拿到 LFS 指针文件，跳过该源")
                continue
            if len(data) < 1000:
                print(f"       ⚠ 文件过小 ({len(data)} bytes)，跳过该源")
                continue
            with open(dst, "wb") as f:
                f.write(data)
            print(f"[ok  ] {name} ({len(data)/1e6:.2f} MB)")
            return True
        except Exception as e:
            print(f"       ✗ 失败: {type(e).__name__} {str(e)[:90]}")
    print(f"[FAIL] {name} 所有镜像均失败")
    return False


def main():
    ok = True
    for name, urls in CANDIDATES.items():
        if not download_one(name, urls):
            ok = False
    if ok:
        print("\n✅ 数据集就绪，位于:", DATA_DIR)
    else:
        print("\n❌ 部分文件下载失败，请检查网络或更换镜像。")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
