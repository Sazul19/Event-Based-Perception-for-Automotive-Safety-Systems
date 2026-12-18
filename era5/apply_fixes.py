"""
Compatibility fixes for the official EMS-YOLO code (Su et al., ICCV 2023).

The official code targets PyTorch 1.10 and older NumPy. These fixes allow it to
run on current Google Colab. They do not change the model, its weights or its
detection logic.

Usage (inside the EMS-YOLO folder):
    python apply_fixes.py
"""
import re
from pathlib import Path

root = Path(".")


def patch(path, old, new, label):
    p = root / path
    s = p.read_text()
    if old in s:
        p.write_text(s.replace(old, new))
        print(f"[fixed]   {label}")
    elif new in s:
        print(f"[ok]      {label} (already applied)")
    else:
        print(f"[warning] {label}: pattern not found in {path}")


# 1. 'visualizer' (used only to record attention maps) is not available on pip.
(root / "visualizer.py").write_text('''from collections import defaultdict


class get_local:
    """Minimal replacement for the 'visualizer' package imported by detect.py."""
    cache = defaultdict(list)
    is_activate = False

    def __init__(self, varname):
        self.varname = varname

    def __call__(self, func):
        return func

    @classmethod
    def activate(cls):
        cls.is_activate = True

    @classmethod
    def clear(cls):
        cls.cache.clear()
''')
print("[fixed]   1. visualizer.py replacement created")

# 2. PyTorch >= 2.6 loads only weights by default; the checkpoint stores the full model.
patch("models/experimental.py",
      "torch.load(attempt_download(w), map_location=map_location)",
      "torch.load(attempt_download(w), map_location=map_location, weights_only=False)",
      "2. torch.load(weights_only=False)")

# 3. np.int and np.float were removed in NumPy 1.24.
for f in ["models/common.py", "utils/datasets.py", "utils/general.py"]:
    p = root / f
    s = p.read_text()
    s2 = re.sub(r"\bnp\.int\b", "int", s)
    s2 = re.sub(r"\bnp\.float\b", "float", s2)
    p.write_text(s2)
    print(f"[fixed]   3. np.int / np.float in {f}" if s2 != s else f"[ok]      3. {f} (already applied)")

# 4. DetectMultiBackend.forward expects a 5-D input; single images are 4-D.
patch("models/common.py",
      "b, T, ch, h, w = im.shape",
      "b, ch, h, w = im.shape[0], *im.shape[-3:]",
      "4. input shape in models/common.py")

# 5. detect.py hard-codes save_img=False, so no output images are written.
patch("detect.py",
      "            save_img=False\n",
      "            # save_img=False\n",
      "5. save_img in detect.py")

# 6. np.trapz was removed in NumPy 2.0 (used for mAP).
patch("utils/metrics.py",
      "ap = np.trapz(np.interp(x, mrec, mpre), x)",
      "ap = getattr(np, 'trapezoid', getattr(np, 'trapz', None))(np.interp(x, mrec, mpre), x)",
      "6. np.trapz in utils/metrics.py")

print("All fixes applied.")
