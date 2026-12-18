"""CLI handoff check: python check_models.py [--smoke]."""
import argparse
from inference import Detector, load_manifest, readiness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Load enabled checkpoints and predict one fixed example.')
    args = parser.parse_args()
    passed = 0
    errors = 0
    for config in load_manifest():
        issues = readiness(config)
        if issues:
            print(f"PENDING {config['id']}: {'; '.join(issues)}")
            continue
        if not args.smoke:
            print(f"ARTIFACTS PRESENT {config['id']}; smoke test still required")
            passed += 1
            continue
        try:
            pred = Detector(config).predict('The library is open today, so I will return my books this afternoon.')
            print(f"PASS {config['id']}: class={pred.predicted_class}; p(AI)={pred.ai_probability:.4f}")
            passed += 1
        except Exception as e:
            print(f"FAIL {config['id']}: {type(e).__name__}: {e}")
            errors += 1
    print(f"{passed} models {'smoke-tested' if args.smoke else 'with artifacts present'}; {errors} failures. Missing model slots remain pending; this is not evaluation.")
    return int(errors > 0)


if __name__ == '__main__':
    raise SystemExit(main())
