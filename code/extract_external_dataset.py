# =============================================================================
# SAFE EXTRACTION (standalone - needs NO variables from earlier cells)
# Unpacks the external dataset (.rar) into /kaggle/working/upg/ext_data and checks that the images are
# readable. The check runs in a SEPARATE Python process, so a damaged file cannot crash the notebook kernel.
# Tries several RAR tools one by one and keeps the first one that gives >98% readable images.
# =============================================================================
import os, sys, json, shutil, subprocess
from pathlib import Path

OUT = Path("/kaggle/working/upg"); OUT.mkdir(parents=True, exist_ok=True)
repo = OUT / "ext_repo"; rar = repo / "ovarian_ultrasound_dataset.rar"; dst = OUT / "ext_data"
if not rar.exists():
    print("RAR not found - cloning the repository again ...")
    shutil.rmtree(repo, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/HananSaadat/ovarian_ultrasound_dataset",
         str(repo)],
        check=True,
        timeout=900
    )
assert rar.exists(), "The archive is missing even after cloning."
head = open(rar, "rb").read(8)
kind = "RAR5" if head[6:7] == bytes([1]) else ("RAR4" if head[:4] == b"Rar!" else "NOT a RAR header - file may be damaged")
print(f"archive: {rar.stat().st_size/1e6:.1f} MB | first bytes {head.hex()} ({kind})")

CHECK = r'''
import os, sys, json
from PIL import Image
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ok = bad = 0; per = {}
for r, _, fs in os.walk(sys.argv[1]):
    for f in sorted(fs):
        if os.path.splitext(f)[1].lower() not in EXT: continue
        cls = os.path.basename(r); per.setdefault(cls, [0, 0])
        try:
            with Image.open(os.path.join(r, f)) as im: im.convert("RGB").load()
            ok += 1; per[cls][0] += 1
        except Exception:
            bad += 1; per[cls][1] += 1
print(json.dumps([ok, bad, per]))
'''
def check():
    r = subprocess.run([sys.executable, "-c", CHECK, str(dst)], capture_output=True, text=True)
    if r.returncode != 0: return None, f"checker process failed (exit {r.returncode})"
    lines = r.stdout.strip().splitlines()
    if not lines:
        return None, "checker returned no output"

    ok, bad, per = json.loads(lines[-1]); return (ok, bad), per

def have(c): return shutil.which(c) is not None
TOOLS = [("unar",   "unar",             lambda: ["unar", "-f", "-o", str(dst), str(rar)]),
         ("bsdtar", "libarchive-tools", lambda: ["bsdtar", "-xf", str(rar), "-C", str(dst)]),
         ("7zz",    "7zip",             lambda: ["7zz", "x", "-y", f"-o{dst}", str(rar)]),
         ("unrar",  "unrar",            lambda: ["unrar", "x", "-o+", str(rar), str(dst) + "/"]),
         ("7z",     "p7zip-full",       lambda: ["7z", "x", "-y", f"-o{dst}", str(rar)])]
subprocess.run(["apt-get", "update", "-qq"], capture_output=True)
best = None
for tool, pkg, cmd in TOOLS:
    if not have(tool): subprocess.run(["apt-get", "install", "-y", "-qq", pkg], capture_output=True)
    if not have(tool): print(f"- {tool}: not available"); continue
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd(), capture_output=True, text=True)
    res, per = check()
    print(f"- {tool}: exit {r.returncode} | readable/unreadable {res} | per folder [readable, unreadable]: {per}")
    if r.returncode == 0 and res and sum(res) and res[0] / sum(res) > 0.98: best = tool; break

if best:
    print(f"\nOK: images extracted with {best} into {dst}")
else:
    print("\nNo tool produced readable images. Sample files from the last attempt:")
    for cls in ("Normal", "PCO", "Dominant_Follicle"):
        d = dst / cls
        if d.exists():
            for f in sorted(os.listdir(d))[:4]:
                p = d / f; print(f"   {cls}/{f} | {p.stat().st_size} bytes | first bytes {open(p, 'rb').read(8).hex()}")
    print("Plan B: download the .rar to your computer (Output panel -> /kaggle/working/upg/ext_repo), unpack it with 7-Zip or WinRAR,")
    print("upload the three folders (Normal, PCO, Dominant_Follicle) as a Kaggle dataset, and attach it to the notebook.")
