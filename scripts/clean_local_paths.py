"""Clean local absolute paths from JSON files for open source release.

This script converts absolute Windows paths to relative paths or placeholders
while preserving file metadata needed for verification.
"""

import json
import re
from pathlib import Path
import argparse


def clean_path(path_str):
    """Convert absolute path to relative or placeholder."""
    if not isinstance(path_str, str):
        return path_str

    # Match Windows absolute paths
    # Project paths -> relative to the project root
    # Legacy project paths -> <OLD_PROJECT>/...
    # Other absolute paths -> <LOCAL_PATH>/...

    # Current project paths
    if "\\Dual_Branch_Net\\" in path_str or "\\Dual-Branch-Net\\" in path_str:
        match = re.search(r'[A-Z]:\\.*?\\Dual[-_]Branch[-_]Net\\(.+)', path_str)
        if match:
            return match.group(1).replace('\\', '/')

    # Old project paths (TA-STS-ConvNet-main)
    if "\\TA-STS-ConvNet-main\\" in path_str:
        match = re.search(r'[A-Z]:\\.*?\\TA-STS-ConvNet-main\\(.+)', path_str)
        if match:
            rel_path = match.group(1).replace('\\', '/')
            # Convert to current project structure
            if rel_path.startswith("data/"):
                return rel_path
            elif rel_path.startswith("EEG_preprocess/") or rel_path.startswith("iEEG_preprocess/"):
                return rel_path.replace("iEEG_preprocess/", "EEG_preprocess/")
            else:
                return f"<OLD_PROJECT>/{rel_path}"

    # Other Windows absolute paths
    if re.match(r'^[A-Z]:\\', path_str):
        match = re.search(r'[A-Z]:\\(.+)', path_str)
        if match:
            return f"<LOCAL_PATH>/{match.group(1).replace(chr(92), '/')}"

    return path_str


def clean_json_value(value):
    """Recursively clean paths in JSON values."""
    if isinstance(value, str):
        return clean_path(value)
    elif isinstance(value, list):
        return [clean_json_value(item) for item in value]
    elif isinstance(value, dict):
        return {key: clean_json_value(val) for key, val in value.items()}
    else:
        return value


def clean_json_file(file_path, dry_run=False):
    """Clean a single JSON file."""
    try:
        # Try UTF-8 with BOM first, fall back to UTF-8
        encodings = ['utf-8-sig', 'utf-8']
        data = None
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    data = json.load(f)
                break
            except UnicodeDecodeError:
                continue

        if data is None:
            raise ValueError(f"Could not decode file with encodings: {encodings}")

        cleaned_data = clean_json_value(data)

        if cleaned_data != data:
            if dry_run:
                print(f"Would clean: {file_path}")
            else:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
                print(f"Cleaned: {file_path}")
            return True
        return False
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be changed without modifying files")
    parser.add_argument("--path", type=Path,
                        help="Specific file or directory to clean (default: entire project)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    target = args.path if args.path else root

    # Find all JSON files
    if target.is_file():
        json_files = [target]
    else:
        json_files = list(target.rglob("*.json"))

    print(f"Found {len(json_files)} JSON files to check")

    cleaned_count = 0
    for json_file in json_files:
        # Skip node_modules and other non-project directories
        if any(part.startswith('.') or part == 'node_modules' for part in json_file.parts):
            continue

        if clean_json_file(json_file, dry_run=args.dry_run):
            cleaned_count += 1

    print(f"\n{'Would clean' if args.dry_run else 'Cleaned'} {cleaned_count} files")


if __name__ == "__main__":
    main()
