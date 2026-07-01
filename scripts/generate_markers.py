#!/usr/bin/env python3
"""Generate ChArUco board and optional ArUco marker images.

Default output matches the calibration app defaults:
- squaresX=5
- squaresY=7
- dictionary=DICT_4X4_50
"""

from pathlib import Path
import argparse
import cv2


DICT_MAP = {
	"4x4_50": cv2.aruco.DICT_4X4_50,
	"5x5_100": cv2.aruco.DICT_5X5_100,
}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Generate ChArUco assets")
	parser.add_argument("--out-dir", default="data/markers", help="Output folder")
	parser.add_argument("--dict", default="4x4_50", choices=DICT_MAP.keys(), help="ArUco dictionary")
	parser.add_argument("--squares-x", type=int, default=5, help="ChArUco squares in X")
	parser.add_argument("--squares-y", type=int, default=7, help="ChArUco squares in Y")
	parser.add_argument("--board-width", type=int, default=2000, help="Board image width in px")
	parser.add_argument("--board-height", type=int, default=2800, help="Board image height in px")
	parser.add_argument("--marker-size", type=int, default=600, help="Standalone marker size in px")
	parser.add_argument("--marker-ids", nargs="*", type=int, default=[0, 1], help="Standalone marker IDs")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	out_dir = Path(args.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	dictionary = cv2.aruco.getPredefinedDictionary(DICT_MAP[args.dict])

	board = cv2.aruco.CharucoBoard(
		(args.squares_x, args.squares_y),
		0.04,
		0.02,
		dictionary,
	)

	board_img = board.generateImage((args.board_width, args.board_height))
	board_name = f"charuco_{args.squares_x}x{args.squares_y}_{args.dict}.png"
	board_path = out_dir / board_name
	cv2.imwrite(str(board_path), board_img)

	for marker_id in args.marker_ids:
		marker_img = cv2.aruco.generateImageMarker(dictionary, marker_id, args.marker_size)
		cv2.imwrite(str(out_dir / f"marker_{marker_id}_{args.dict}.png"), marker_img)

	print(f"Saved ChArUco board: {board_path}")


if __name__ == "__main__":
	main()
