"""Observe a small set of alternate inputs and raw predictions."""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from diagnose_capability import emit
from evaluate_capability import BASE, judge


async def checks():
    import httpx
    from api.server import app, _inference, _vlm_inference
    cases = json.loads((BASE / "cases.json").read_text(encoding="utf-8"))["cases"]
    from solver.engines._text_select_v8 import solve_text
    source = next(c for c in cases if c["id"] == "1005_amort_1")
    def known_count():
        data = solve_text((ROOT / source["image"]).read_bytes(),
            prompt_img=(ROOT / source["extra"]["prompt_img"]["$file"]).read_bytes(), expect=2)
        body = {"code": data.get("code", 0), "data": data}
        return {"body": body, **judge(source, body)}
    emit("text_bytes_known_prompt_count", known_count)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://evaluation.local") as client:
        for cid in ("1005_qingtongbu", "1023_yidun_panel", "1024_tianai_curve", "1027_math_10"):
            case = next(c for c in cases if c["id"] == cid)
            extra = {}
            if cid.startswith("1005"):
                result = json.loads((BASE / "qingtongbu/text-click/001/result.json").read_text(encoding="utf-8"))
                extra["words"] = [p["char"] for p in result["answer"]["points"]]
            body = (await client.post("/solve", json={"type": case["type"], "image": str(ROOT / case["image"]), "extra": extra})).json()
            emit(cid + "_local_path", lambda body=body, case=case: {"body": body, **judge(case, body)})
    _inference.close()
    _vlm_inference.close()
    from solver.ocr import crnn63_ocr
    for cid in ("1001_synthetic_0", "1001_synthetic_2", "1002_ocr_02", "1002_ocr_08", "1003_synthetic_0"):
        c = next(c for c in cases if c["id"] == cid)
        emit(cid + "_raw_crnn", lambda c=c: {"raw_read": crnn63_ocr((ROOT / c["image"]).__fspath__(), c["type"]), "expected": c["oracle"]["value"]})


if __name__ == "__main__":
    from solver.runtime import configure_cpu
    configure_cpu()
    asyncio.run(checks())
