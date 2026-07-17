#!/usr/bin/env python3
"""Utility placeholder for documenting or validating training dataset manifests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--output', default='train_manifest.json')
    args = parser.parse_args()
    root = Path(args.dataset_root)
    files = sorted(str(p.relative_to(root)) for p in root.glob('*.parquet'))
    Path(args.output).write_text(json.dumps({'dataset_root': str(root), 'parquet_files': files}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
