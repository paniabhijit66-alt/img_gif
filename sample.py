import argparse

from PIL import Image
from inrgif.video_to_gif import make_gif, save


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a video file to GIF.")
    parser.add_argument("video", help="Path to the input video")
    parser.add_argument("-o", "--output", default="output.gif", help="Output GIF path")
    args = parser.parse_args()

    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS

    gif = make_gif(args.video)
    save(gif, args.output)
    print(f"Saved GIF to {args.output}")


if __name__ == "__main__":
    main()
