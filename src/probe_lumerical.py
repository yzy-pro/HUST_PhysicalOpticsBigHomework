"""Optional read-only startup check; no simulation run or license-settings edits."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("MODE", "FDTD"))
    parser.add_argument(
        "--api",
        type=Path,
        default=Path(r"D:\Program Files\ANSYS Inc\v251\Lumerical\api\python"),
    )
    args = parser.parse_args()
    if not (args.api / "lumapi.py").is_file():
        parser.error("Pass the directory containing lumapi.py with --api")
    sys.path.insert(0, str(args.api))
    import lumapi

    try:
        with getattr(lumapi, args.product)(hide=True) as app:
            app.eval("check_value=1+1;")
            if app.getv("check_value") != 2:
                raise RuntimeError("Unexpected Lumerical script result")
            print(f"{args.product} CAD API available; engine license not tested.")
    except lumapi.LumApiError as error:
        raise SystemExit(f"{args.product} API: {error}") from error


if __name__ == "__main__":
    main()
