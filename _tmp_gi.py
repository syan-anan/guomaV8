import pathlib
p = pathlib.Path(".gitignore")
t = p.read_text(encoding="utf-8")
t = t.replace("cnn/*.onnx", "# cnn/*.onnx   (runtime models are tracked)")
t = t.replace("*.onnx", "# *.onnx     (runtime models are tracked)")
t = t.replace("\ncnn/\n", "\n# cnn/            (runtime models are tracked)\n")
p.write_text(t, encoding="utf-8", newline="")
print("gitignore patched")
print([l for l in t.splitlines() if "onnx" in l or l.strip()=="cnn/" or "cnn/" in l][:8])