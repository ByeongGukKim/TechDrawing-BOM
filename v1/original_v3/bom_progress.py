"""Small line protocol shared with the nested original detector."""
import json
import os


def report(percent, stage, detail=""):
    if os.environ.get("BOM_PROGRESS") == "1":
        print("BOM_PROGRESS " + json.dumps([int(percent), stage, detail], ensure_ascii=False), flush=True)


def stage_items(items, start, end, stage, *, label=str, unit="도면"):
    total = len(items)
    for done, item in enumerate(items):
        report(start + (end-start)*done/total, stage,
               f"{unit} {done}/{total} 완료 · {label(item)} 처리 중")
        yield item
    report(end, stage, f"{unit} {total}/{total} 완료")
