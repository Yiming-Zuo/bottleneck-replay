import argparse
import json
import sys
from pathlib import Path

def main(argv=None):
    parser = argparse.ArgumentParser(prog='bottleneck-replay')
    commands = parser.add_subparsers(required=True, dest='command')
    analytic = commands.add_parser('gaussian', help='check the known Gaussian rejection curves and label flow')
    analytic.add_argument('--steps', required=True, type=int, help='parity iterations per engineering trace')
    analytic.add_argument('--seed', required=True, type=int)
    analytic.add_argument('--tuning-rounds', type=int, default=2)
    analytic.add_argument('--validate', action='store_true', help='also run independent 2x probes and small perturbations')
    molecular = commands.add_parser('molecular', help='run one configured development stream')
    molecular.add_argument('--config', required=True, type=Path)
    molecular.add_argument('--data-dir', required=True, type=Path)
    molecular.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'gaussian':
        from .gaussian import gaussian_diagnostics
        readings = gaussian_diagnostics(steps=args.steps, seed=args.seed, tuning_rounds=args.tuning_rounds, validation=args.validate, progress=lambda name: print(name, file=sys.stderr))
        json.dump(readings, sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
        print()
        if args.validate and (not readings['validation']['passed']):
            return 1
    else:
        from .molecular_run import run_molecular
        run_molecular(args.config, args.data_dir, args.output)
        print(args.output / 'run.json')
if __name__ == '__main__':
    sys.exit(main())
