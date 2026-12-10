import argparse
import multiprocessing
from pathlib import Path

from tqdm import tqdm

from src.runtime import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args, overrides = parser.parse_known_args()
    config = load_config(overrides)
    if config.dataset == "av1":
        from src.datamodule.av1_extractor import Av1Extractor

        extractor_class, extension = Av1Extractor, "*.csv"
    else:
        from src.datamodule.av2_extractor import Av2Extractor

        extractor_class, extension = Av2Extractor, "*.parquet"
    for split in ("train", "val", "test"):
        output = resolve_path(config.data_root) / split
        output.mkdir(parents=True, exist_ok=True)
        extractor = extractor_class(save_path=output, mode=split)
        files = sorted((args.raw_root / split).rglob(extension))
        if args.workers > 1:
            with multiprocessing.Pool(args.workers) as pool:
                list(
                    tqdm(pool.imap(extractor.save, files), total=len(files), desc=split)
                )
        else:
            for file in tqdm(files, desc=split):
                extractor.save(file)


if __name__ == "__main__":
    main()
