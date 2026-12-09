from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


SHOWCASE = Path(__file__).resolve().parent
ORIGINAL_VIDEO = SHOWCASE.parent / "电网设备异物检测系统.wmv"


def main() -> None:
    parser = argparse.ArgumentParser(description="构建带原项目录像的静态展示")
    parser.add_argument("--video", type=Path, default=ORIGINAL_VIDEO, help="原始录像路径")
    parser.add_argument("--original-chapters", action="store_true",
                        help="为原版录像生成已有章节，即使源文件使用了其他名称")
    parser.add_argument("--output", type=Path, default=SHOWCASE / "dist", help="展示输出目录")
    parser.add_argument("--ffmpeg", type=Path, help="指定 FFmpeg 可执行文件")
    args = parser.parse_args()

    ffmpeg = str(args.ffmpeg.resolve()) if args.ffmpeg else shutil.which("ffmpeg")
    if not ffmpeg or not Path(ffmpeg).is_file():
        parser.error("请安装包含 libx264 的 FFmpeg 并将其加入 PATH")
    if not args.video.is_file():
        parser.error(f"找不到源录像：{args.video}")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        staged = Path(temp)
        video = staged / "demo.mp4"
        has_chapters = args.original_chapters or args.video.resolve() == ORIGINAL_VIDEO.resolve()
        try:
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(args.video.resolve()), "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
                "-c:a", "aac", "-movflags", "+faststart", str(video),
            ], check=True)
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
                "-i", str(video), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-",
            ], check=True)
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", "12" if has_chapters else "0", "-i", str(video),
                "-frames:v", "1", "-vf", "scale=960:-2", str(staged / "poster.jpg"),
            ], check=True)
            if not (staged / "poster.jpg").is_file():
                raise RuntimeError("无法从录像提取封面")
        except subprocess.CalledProcessError as error:
            parser.exit(1, f"录像转码失败，FFmpeg 退出码 {error.returncode}\n")
        page = (SHOWCASE / "index.html").read_text(encoding="utf-8")
        if has_chapters:
            shutil.copyfile(SHOWCASE / "chapters.vtt", staged / "chapters.vtt")
            (staged / "chapters.vtt").replace(args.output / "chapters.vtt")
        (staged / "index.html").write_text(
            page.replace("__ORIGINAL_CHAPTERS__", "true" if has_chapters else "false"),
            encoding="utf-8",
        )
        (staged / "poster.jpg").replace(args.output / "poster.jpg")
        video.replace(args.output / "demo.mp4")
        (staged / "index.html").replace(args.output / "index.html")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
