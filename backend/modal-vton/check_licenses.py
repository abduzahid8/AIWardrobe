#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def normalize_name(value):
    return re.sub(r"[-_.]+", "-", value.strip().lower())


def inspect_licenses(packages, policy, check_required=True):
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
        if any(marker in license_text for marker in allowed_markers) or re.search(r"\bmit\b", license_text):
            continue
        nvidia_markers = [
            exception["required_license_marker"].lower(),
            *(m.lower() for m in exception.get("alternate_license_markers", [])),
        ]
        if (
            name.startswith(exception["package_prefix"])
            and any(marker in license_text for marker in nvidia_markers)
        ):
            platform_exceptions.append(name)
            continue
        failures.append(f"unapproved or unknown license: {name} ({license_text or 'empty'})")

    if check_required:
        for raw_name, expected_version in policy["required_packages"].items():
            name = normalize_name(raw_name)
            if expected_version in ("*", None, ""):
                if name not in found:
                    failures.append(f"required distribution {name} is absent")
            elif found.get(name) != expected_version:
                failures.append(f"required distribution {name}=={expected_version} is absent or mismatched")
    return failures, sorted(set(platform_exceptions))


def main():
    parser = argparse.ArgumentParser(description="Fail closed on unreviewed Modal runtime licenses.")
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("license_policy.json"))
    parser.add_argument("--skip-required", action="store_true", help="Skip required_packages check (for CPU pose image)")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    result = subprocess.run(
        ["pip-licenses", "--format=json", "--from=mixed"],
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
    try:
        import importlib.metadata as importlib_metadata
        for pkg in packages:
            lic = str(pkg.get("License") or "").strip()
            if not lic or lic.lower() == "unknown":
                try:
                    meta = importlib_metadata.metadata(str(pkg.get("Name") or ""))
                    expr = meta.get("License-Expression") or meta.get("License") or ""
                    if expr:
                        pkg["License"] = expr
                except importlib_metadata.PackageNotFoundError:
                    pass
    except Exception:
        pass
    failures, platform_exceptions = inspect_licenses(packages, policy, check_required=not args.skip_required)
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
