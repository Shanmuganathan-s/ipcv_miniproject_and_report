from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fer_gabor_svm.prepare_dataset import main as prepare_main
from fer_gabor_svm.train import main as train_main
from fer_gabor_svm.inference import main as inference_main


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Facial Expression Recognition using Gabor Filter Bank + SVM"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare", help="Split a folder-per-class dataset into train and test sets"
    )
    prepare_parser.add_argument(
        "--source",
        required=True,
        help="Path to source dataset with class subfolders",
    )
    prepare_parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of images to place in the test set",
    )
    prepare_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting",
    )

    subparsers.add_parser("train", help="Train and evaluate the model")

    predict_parser = subparsers.add_parser("predict", help="Predict emotion for one image")
    predict_parser.add_argument("--image", required=True, help="Path to input face image")

    subparsers.add_parser("webcam", help="Run live webcam emotion recognition")

    args = parser.parse_args()

    if args.command == "prepare":
        prepare_main(source=args.source, test_size=args.test_size, seed=args.seed)
    elif args.command == "train":
        train_main()
    elif args.command == "predict":
        inference_main(image_path=args.image)
    elif args.command == "webcam":
        inference_main(use_webcam=True)
