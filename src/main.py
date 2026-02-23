import argparse


def main():
    parser = argparse.ArgumentParser(description="Cart-Pole Control Project")
    parser.add_argument(
        "--mode",
        choices=["pd", "lqr", "compare", "push", "plot"],
        required=True,
        help="Choose experiment mode",
    )

    args = parser.parse_args()

    if args.mode == "pd":
        from src.experiments.run_pd import main as run_pd
        run_pd()

    elif args.mode == "lqr":
        from src.experiments.run_lqr import main as run_lqr
        run_lqr()

    elif args.mode == "compare":
        from src.experiments.compare import main as compare
        compare()

    elif args.mode == "push":
        from src.experiments.push_test import main as push_test
        push_test()

    elif args.mode == "plot":
        from src.experiments.plot_logs import main as plot_logs
        plot_logs()


if __name__ == "__main__":
    main()