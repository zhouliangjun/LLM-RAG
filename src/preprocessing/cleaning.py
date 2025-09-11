"""数据清洗工具：去除文本中的英文与斜杠字符。

用法：
  python -m src.preprocessing.cleaning --input data/raw/in.txt --output data/processed/out.txt
"""

from __future__ import annotations

import argparse
import re


def remove_english_and_slash(input_file: str, output_file: str) -> None:
    with open(input_file, "r", encoding="utf-8") as f_in:
        content = f_in.read()
    filtered_content = re.sub(r"[A-Za-z/]", "", content)
    with open(output_file, "w", encoding="utf-8") as f_out:
        f_out.write(filtered_content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove English letters and '/' from text file")
    parser.add_argument("--input", required=True, help="输入文件路径")
    parser.add_argument("--output", required=True, help="输出文件路径")
    args = parser.parse_args()

    remove_english_and_slash(args.input, args.output)
    print(f"处理完成，已生成新文件：{args.output}")


if __name__ == "__main__":
    main()

