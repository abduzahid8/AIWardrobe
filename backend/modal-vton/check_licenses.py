#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def normalize_name(value):
    return re.sub(r"[-_.]+", "-", value.strip().lower())


def inspect_licenses(packages, policy):
    failures = []
    platform_exceptions = []
    found = {}
    forbidden_names = {normalize_name(name) for name in policy["forbidden_packages"]}
    allowed_markers = tuple(marker.lower() for marker in policy["permissive_license_markers"])
    forbidden_markers = tuple(marker.lower() for marker in policy["forbidden_license_markers"])
    exception = policy["nvidia_runtime_license_exception"]

    for package in packages:
        name = normalize_name(str(package.get("Name") or ""))
        version = str(package.get("Version") or "")
        license_text = str(package.get("License") or "").strip().lower()
        if not name:
            failures.append("distribution with missing name")
            continue
        found[name] = version
        if name in forbidden_names:
            failures.append(f"forbidden distribution installed: {name}")
            continue
        if any(marker in license_text for marker in forbidden_markers):
            failures.append(f"non-commercial license detected: {name}")
            continue
        if any(marker in license_text for marker in allowed_markers):
            continue
        if (
            name.startswith(exception["package_prefix"])
            and exception["required_license_marker"].lower() in license_text
        ):
            platform_exceptions.append(name)
            continue
        failures.append(f"unapproved or unknown license: {name}")

    for raw_name, expected_version in policy["required_packages"].items():
        name = normalize_name(raw_name)
        if found.get(name) != expected_version:
            failures.append(f"required distribution {name}=={expected_version} is absent or mismatched")
    return failures, sorted(set(platform_exceptions))


def main():
    parser = argparse.ArgumentParser(description="Fail closed on unreviewed Modal runtime licenses.")
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("license_policy.json"))
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    result = subprocess.run(
        ["pip-licenses", "--format=json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        print("License check failed: pip-licenses could not inspect the environment.", file=sys.stderr)
        return result.returncode or 1
    try:
        packages = json.loads(result.stdout)
    except json.JSONDecodeError:
        print("License check failed: pip-licenses returned invalid JSON.", file=sys.stderr)
        return 1
    failures, platform_exceptions = inspect_licenses(packages, policy)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    if platform_exceptions:
        print(
            "REVIEWED PLATFORM LICENSES: " + ", ".join(platform_exceptions),
            file=sys.stderr,
        )
    print("License policy passed; fashn-human-parser is not installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
