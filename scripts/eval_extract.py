"""核对标注样例的订单号和诉求类型，并打印期望方案供人工检查。"""

import argparse
import json
from pathlib import Path

import httpx

SAMPLES = Path(__file__).resolve().parent.parent / "tests/data/extract_samples.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    passed = 0

    with httpx.Client(base_url=args.base_url, timeout=90, trust_env=False) as client:
        for index, sample in enumerate(samples, 1):
            text = sample["text"]
            expected = sample["expected"]
            try:
                response = client.post("/api/extract", json={"text": text})
                response.raise_for_status()
                result = response.json()
                actual = {field: result[field] for field in expected}
                solution = result["expected_solution"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                print(f"[FAIL] #{index} {text}\n       请求失败：{exc}")
                continue

            ok = actual == expected and isinstance(solution, str) and bool(solution.strip())
            passed += ok
            print(f"[{'PASS' if ok else 'FAIL'}] #{index} {text}")
            print(f"       期望 {expected}")
            print(f"       实际 {actual}，方案：{solution}")

    print(f"\n{passed}/{len(samples)} 通过")
    return 0 if passed == len(samples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
